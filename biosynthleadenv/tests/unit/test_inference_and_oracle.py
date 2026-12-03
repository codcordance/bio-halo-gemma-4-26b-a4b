"""The inference client, the surrogate's calibration, and the task store."""

from __future__ import annotations

import json
from typing import Any

import pytest

from biosynthleadenv.inference.client import (
    EPISODE_PROMPT_TOKEN_FLOOR,
    FatalInferenceError,
    InferenceClient,
    InferenceError,
    _parse_completion,
    context_preflight,
)
from biosynthleadenv.manifest import default_manifest
from biosynthleadenv.pharmacology.descriptors import (
    descriptor_vector,
    fingerprint_from_base64,
    fingerprint_to_base64,
    morgan_fingerprint,
    pains_alerts,
    tanimoto,
)
from biosynthleadenv.pharmacology.surrogate import (
    PharmacologyError,
    SurrogateOracle,
    TargetPanel,
    leave_one_out_calibration,
)
from biosynthleadenv.tasks.records import PrivateTask, PublicTask, TaskRecord
from biosynthleadenv.tasks.store import (
    TaskStoreError,
    load_tasks,
    read_task,
    split_path,
    write_tasks,
)


# ------------------------------------------------------------- a fake endpoint
class FakeResponse:
    def __init__(self, payload: Any, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload) if not isinstance(payload, str) else payload

    def json(self) -> Any:
        if isinstance(self._payload, str):
            raise json.JSONDecodeError("not json", self._payload, 0)
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError("error", request=None, response=None)  # type: ignore[arg-type]


class FakeHttpClient:
    """Stands in for ``httpx.Client`` so the client's own logic is what is tested."""

    def __init__(self, *, models=None, completions=None, **_: Any):
        self._models = models if models is not None else ["served/model-a"]
        self._completions = list(completions or [])
        self.posts: list[dict[str, Any]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def get(self, url: str, headers=None):
        return FakeResponse({"data": [{"id": name} for name in self._models]})

    def post(self, url: str, headers=None, json=None):  # noqa: A002 - mirrors httpx
        self.posts.append(json or {})
        if not self._completions:
            return FakeResponse(
                {
                    "choices": [
                        {"message": {"content": "ok", "tool_calls": []}, "finish_reason": "stop"}
                    ],
                    "usage": {"total_tokens": 7},
                }
            )
        return self._completions.pop(0)


@pytest.fixture
def patched_httpx(monkeypatch):
    created: list[FakeHttpClient] = []
    state: dict[str, Any] = {"models": ["served/model-a"], "completions": []}

    def factory(**kwargs: Any) -> FakeHttpClient:
        client = FakeHttpClient(
            models=state["models"], completions=state["completions"], **kwargs
        )
        created.append(client)
        return client

    monkeypatch.setattr("biosynthleadenv.inference.client.httpx.Client", factory)
    return state, created


def test_the_model_is_resolved_by_substring_match(patched_httpx):
    state, _ = patched_httpx
    state["models"] = ["DevQuasar/google.gemma-4-26B-A4B-it-GGUF", "other/model"]
    client = InferenceClient(endpoint="http://x/v1", model="google/gemma-4-26b-a4b-it")
    assert client.resolve_model() == "DevQuasar/google.gemma-4-26B-A4B-it-GGUF"


def test_an_exact_model_id_wins(patched_httpx):
    state, _ = patched_httpx
    state["models"] = ["a/b", "a/b-extra"]
    assert InferenceClient(endpoint="http://x/v1", model="a/b").resolve_model() == "a/b"


def test_a_sole_served_model_needs_no_flag(patched_httpx):
    state, _ = patched_httpx
    state["models"] = ["only/one"]
    assert InferenceClient(endpoint="http://x/v1").resolve_model() == "only/one"


def test_ambiguity_without_a_model_flag_is_an_error_that_lists_the_options(patched_httpx):
    state, _ = patched_httpx
    state["models"] = ["one/a", "two/b"]
    with pytest.raises(InferenceError) as error:
        InferenceClient(endpoint="http://x/v1").resolve_model()
    assert "pass --model" in str(error.value)
    assert "one/a" in str(error.value)


def test_an_unserved_model_is_an_error_that_lists_what_is_available(patched_httpx):
    state, _ = patched_httpx
    state["models"] = ["one/a"]
    with pytest.raises(InferenceError) as error:
        InferenceClient(endpoint="http://x/v1", model="nope").resolve_model()
    assert "Available" in str(error.value)


def test_completion_sends_tools_and_a_seed(patched_httpx):
    _, created = patched_httpx
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a", seed=99)
    completion = client.complete(
        [{"role": "user", "content": "hi"}], [{"type": "function", "function": {"name": "t"}}]
    )
    assert completion.content == "ok"
    body = [c for c in created if c.posts][-1].posts[-1]
    assert body["seed"] == 99
    assert body["tool_choice"] == "auto"
    assert body["model"] == "served/model-a"


def test_a_retryable_status_is_retried_then_reported(patched_httpx, monkeypatch):
    state, _ = patched_httpx
    monkeypatch.setattr("biosynthleadenv.inference.client.time.sleep", lambda _: None)
    state["completions"] = [FakeResponse({"error": "busy"}, status_code=503)] * 3
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a", max_retries=3)
    with pytest.raises(InferenceError) as error:
        client.complete([{"role": "user", "content": "hi"}])
    assert "after 3 attempts" in str(error.value)


def test_a_context_overflow_fails_fast_and_quotes_the_endpoint(patched_httpx, monkeypatch):
    """A bare 400 is useless; the body is the only thing that names the real cause.

    This is the exact shape LM Studio returns when the prompt exceeds the *loaded*
    context length, which is a server setting and not a property of the model.
    """
    state, created = patched_httpx
    monkeypatch.setattr("biosynthleadenv.inference.client.time.sleep", lambda _: None)
    state["completions"] = [
        FakeResponse(
            {"error": {"message": "Trying to keep the first 9001 tokens when context the "
                                  "overflows. However, the model is loaded with context "
                                  "length of only 8192 tokens"}},
            status_code=400,
        )
    ]
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a", max_retries=3)
    with pytest.raises(FatalInferenceError) as error:
        client.complete([{"role": "user", "content": "hi"}])
    message = str(error.value)
    assert "context length of only 8192" in message
    assert "after 3 attempts" not in message
    assert len([c for c in created if c.posts]) == 1, "a 400 must not be retried"


def test_a_fatal_rejection_is_still_an_inference_error(patched_httpx):
    """Callers catch ``InferenceError``; the fail-fast subclass must not escape them."""
    state, _ = patched_httpx
    state["completions"] = [FakeResponse({"error": "no such model"}, status_code=404)]
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a")
    with pytest.raises(InferenceError) as error:
        client.complete([{"role": "user", "content": "hi"}])
    assert isinstance(error.value, FatalInferenceError)
    assert "no such model" in str(error.value)


def test_a_non_json_error_body_is_reported_verbatim(patched_httpx):
    state, _ = patched_httpx
    state["completions"] = [FakeResponse("upstream connect error", status_code=400)]
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a")
    with pytest.raises(FatalInferenceError) as error:
        client.complete([{"role": "user", "content": "hi"}])
    assert "upstream connect error" in str(error.value)


# ----------------------------------------------------- context-window discovery
class _DiscoveryClient:
    """An ``httpx.Client`` stand-in that answers each discovery URL differently."""

    def __init__(self, routes: dict[str, Any], **_: Any):
        self._routes = routes

    def __enter__(self):
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def get(self, url: str, headers=None):
        for fragment, payload in self._routes.items():
            if fragment in url:
                return FakeResponse(payload)
        return FakeResponse({"error": "not found"}, status_code=404)


@pytest.fixture
def discovery(monkeypatch):
    routes: dict[str, Any] = {}
    monkeypatch.setattr(
        "biosynthleadenv.inference.client.httpx.Client",
        lambda **kwargs: _DiscoveryClient(routes, **kwargs),
    )
    return routes


def test_lm_studios_loaded_context_is_preferred_over_the_architectural_maximum(discovery):
    """The number that rejects a prompt is the loaded one, not what the model allows."""
    discovery["/v1/models"] = {"data": [{"id": "served/model-a"}]}
    discovery["/api/v0/models"] = {
        "data": [
            {"id": "served/model-a", "loaded_context_length": 8192, "max_context_length": 262144}
        ]
    }
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a")
    window = client.context_window()
    assert window == {"loaded": 8192, "maximum": 262144, "source": "lmstudio"}


def test_vllms_max_model_len_is_read_from_the_openai_listing(discovery):
    discovery["/v1/models"] = {"data": [{"id": "served/model-a", "max_model_len": 131072}]}
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a")
    window = client.context_window()
    assert window["loaded"] == 131072
    assert window["source"] == "openai"


def test_an_unloaded_models_architectural_maximum_is_not_mistaken_for_the_served_window(
    discovery,
):
    """LM Studio lists models it has not loaded; those carry only the architectural max.

    Treating that as the served window would pass the preflight for a model about to be
    JIT-loaded at some much smaller default — the precise failure the preflight exists to
    catch — so ``loaded`` stays ``None`` and the check is skipped instead.
    """
    discovery["/v1/models"] = {"data": [{"id": "served/model-a"}]}
    discovery["/api/v0/models"] = {
        "data": [{"id": "served/model-a", "max_context_length": 262144}]
    }
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a")
    window = client.context_window()
    assert window["loaded"] is None
    assert window["maximum"] == 262144
    assert context_preflight(window, max_tokens=2048)["sufficient"] is None


def test_an_endpoint_that_reports_no_context_is_not_guessed_at(discovery):
    discovery["/v1/models"] = {"data": [{"id": "served/model-a"}]}
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a")
    assert client.context_window() == {"loaded": None, "maximum": None, "source": None}


def test_the_preflight_rejects_a_context_too_small_for_one_episode():
    verdict = context_preflight(
        {"loaded": 8192, "maximum": 262144, "source": "lmstudio"}, max_tokens=2048
    )
    assert verdict["sufficient"] is False
    assert "8192" in verdict["advice"]
    assert "262144" in verdict["advice"]
    assert verdict["required_tokens"] == EPISODE_PROMPT_TOKEN_FLOOR + 2048


def test_the_preflight_accepts_a_context_with_room_for_one_episode():
    verdict = context_preflight({"loaded": 32768, "maximum": 262144}, max_tokens=2048)
    assert verdict["sufficient"] is True


def test_the_preflight_is_skipped_rather_than_guessed_when_nothing_is_reported():
    verdict = context_preflight({"loaded": None, "maximum": None}, max_tokens=2048)
    assert verdict["sufficient"] is None
    assert "skipped" in verdict["advice"]


def test_a_response_without_choices_is_rejected():
    with pytest.raises(InferenceError):
        _parse_completion({"usage": {}})


def test_tool_calls_are_passed_through_verbatim():
    completion = _parse_completion(
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"id": "1", "function": {"name": "t", "arguments": "{}"}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )
    assert completion.tool_calls[0]["function"]["name"] == "t"
    assert completion.finish_reason == "tool_calls"


def test_identity_probes_the_chat_template(patched_httpx):
    client = InferenceClient(endpoint="http://x/v1", model="served/model-a")
    identity = client.identity()
    assert identity["resolved_model"] == "served/model-a"
    assert identity["chat_template_ok"] is True
    assert identity["probe_reply"] == "ok"


# -------------------------------------------------------------------- the oracle
def _payload() -> dict[str, Any]:
    ligands = [
        ("CCO", 5.0),
        ("CCCO", 5.5),
        ("CCCCO", 6.0),
        ("c1ccccc1O", 7.0),
        ("c1ccccc1OC", 7.5),
        ("c1ccc(O)cc1O", 8.0),
    ]
    return {
        "provider": "surrogate_v1",
        "targets": {
            "ON": {
                "fingerprints": [
                    fingerprint_to_base64(morgan_fingerprint(smiles)) for smiles, _ in ligands
                ],
                "pki": [value for _, value in ligands],
                "ligands": [smiles for smiles, _ in ligands],
                "nn_distance_p95": 0.6,
            },
            "OFF": {
                "fingerprints": [
                    fingerprint_to_base64(morgan_fingerprint(smiles)) for smiles, _ in ligands
                ],
                "pki": [4.0] * len(ligands),
                "ligands": [smiles for smiles, _ in ligands],
            },
        },
    }


def test_the_oracle_predicts_and_reports_its_own_uncertainty():
    manifest = default_manifest()
    oracle = SurrogateOracle(_payload(), manifest)
    assert oracle.target_ids == ("OFF", "ON")
    assert oracle.reference_size("ON") == 6

    near = oracle.predict("ON", "c1ccccc1O")
    far = oracle.predict("ON", "C1CC2(CCC1)CCC1(CCCCC1)CC2")
    assert near.predicted_abs_err < far.predicted_abs_err
    assert near.max_similarity > far.max_similarity
    low, high = manifest["pharmacology"]["pki_clip"]
    assert low <= near.pki <= high
    # The per-target in-distribution cut comes from the release, not the manifest.
    assert near.in_distribution is True
    assert far.in_distribution is False


def test_predictions_are_cached_and_identical():
    oracle = SurrogateOracle(_payload(), default_manifest())
    first = oracle.predict("ON", "CCO")
    assert oracle.predict("ON", "CCO") is first
    # Canonicalisation means a different spelling is the same query.
    assert oracle.predict("ON", "OCC") is first


def test_selectivity_margin_uses_the_worst_off_target():
    oracle = SurrogateOracle(_payload(), default_manifest())
    panel = TargetPanel(on_target="ON", off_targets=("OFF",))
    margin = oracle.selectivity_margin(panel, "c1ccccc1O")
    predictions = oracle.predict_panel(panel, "c1ccccc1O")
    assert margin == pytest.approx(predictions["ON"].pki - predictions["OFF"].pki)


def test_an_unknown_target_or_molecule_is_an_explicit_error():
    oracle = SurrogateOracle(_payload(), default_manifest())
    with pytest.raises(PharmacologyError) as error:
        oracle.predict("NOT_A_TARGET", "CCO")
    assert "not in the release pharmacology panel" in str(error.value)
    with pytest.raises(PharmacologyError):
        oracle.predict("ON", "this is not a molecule")


def test_a_provider_mismatch_between_release_and_manifest_is_refused():
    payload = {**_payload(), "provider": "something_else"}
    with pytest.raises(PharmacologyError) as error:
        SurrogateOracle(payload, default_manifest())
    assert "built with pharmacology provider" in str(error.value)


def test_leave_one_out_calibration_reports_coverage_and_a_fit():
    summary = leave_one_out_calibration(_payload(), default_manifest())
    assert summary["targets"]["ON"]["n"] > 0
    assert 0.0 <= summary["targets"]["ON"]["coverage_at_predicted"] <= 1.0
    overall = summary["overall"]
    assert overall["n"] > 0
    assert "fitted_q90_err_floor" in overall
    assert overall["manifest_err_floor"] == default_manifest()["pharmacology"]["err_floor"]


# --------------------------------------------------------------- descriptors
def test_descriptor_vector_has_the_manifest_declared_width():
    manifest = default_manifest()
    vector = descriptor_vector("c1ccccc1O")
    assert len(vector) == manifest["pharmacology"]["descriptor_count"]


def test_fingerprints_round_trip_through_base64():
    fingerprint = morgan_fingerprint("c1ccccc1O")
    restored = fingerprint_from_base64(fingerprint_to_base64(fingerprint))
    assert tanimoto(fingerprint, restored) == 1.0


def test_pains_alerts_are_named_and_sorted():
    alerts = pains_alerts("Oc1ccc(C[C@@H](N)C(=O)O)cc1O")
    assert alerts
    assert list(alerts) == sorted(alerts)


# -------------------------------------------------------------- the task store
def test_tasks_round_trip_through_jsonl(tmp_path):
    public = PublicTask(
        task_id="t",
        mode="design",
        on_target={"target_id": "ON"},
        off_targets=(),
        advertised_target_pki_min=7.0,
        advertised_max_off_pki=5.0,
        advertised_max_foreign_enzymes=4,
        starting_candidates=("tyr__L_c",),
        max_tool_calls=12,
        rung="B",
        objective="o",
    )
    private = PrivateTask(
        split="val",
        pair_id="p",
        target_pki_min=7.0,
        max_off_pki=5.0,
        max_foreign_enzymes=4,
        reference_solutions=(),
    )
    task = TaskRecord(task_id="t", public=public, private=private)
    path = tmp_path / "tasks_val.jsonl"
    assert write_tasks(path, [task]) == 1
    assert load_tasks(path) == [task]
    assert read_task(path, "t") == task
    with pytest.raises(TaskStoreError):
        read_task(path, "missing")


def test_a_missing_task_file_says_how_to_make_one(tmp_path):
    with pytest.raises(TaskStoreError) as error:
        load_tasks(tmp_path / "tasks_nope.jsonl")
    assert "tasks generate" in str(error.value)


def test_a_malformed_task_line_is_reported_with_its_line_number(tmp_path):
    path = tmp_path / "tasks_bad.jsonl"
    path.write_text('{"task_id": "x"}\n', encoding="utf-8")
    with pytest.raises(TaskStoreError) as error:
        load_tasks(path)
    assert ":1" in str(error.value)


def test_split_paths_follow_the_convention(tmp_path):
    assert split_path("val", tmp_path).name == "tasks_val.jsonl"
