"""An OpenAI-compatible inference client.

Works against vLLM, LM Studio or any endpoint that implements
``POST /chat/completions`` with function calling.  Nothing here special-cases a model:
``--model`` is a plain string, and when it is omitted the client asks the endpoint which
models it serves and picks the best substring match, printing what it resolved.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

DEFAULT_ENDPOINT = "http://localhost:1234/v1"
DEFAULT_TIMEOUT = 600.0
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

#: Prompt tokens a *full* episode reaches on its last turn, measured rather than assumed:
#: a twelve-call episode against gemma-4-26B on 2026-12-03 spent 55 743 prompt tokens over
#: 13 completions, which puts the final turn near 6 800.  Rounded up, and used only to
#: warn — never to cap or truncate anything.
EPISODE_PROMPT_TOKEN_FLOOR = 7000


class InferenceError(RuntimeError):
    """Raised when the endpoint cannot be reached or returns an unusable response."""


class FatalInferenceError(InferenceError):
    """A rejection that will not become valid on a retry, so it is raised immediately.

    A 4xx that is not in :data:`RETRYABLE_STATUS` means the endpoint understood the
    request and refused it.  Retrying wastes the episode's wall clock and, worse, buries
    the cause: LM Studio reports *a prompt longer than the loaded context* as a bare
    ``400 Bad Request``, and the reason is only ever in the response body.
    """


def _error_detail(response: httpx.Response, *, limit: int = 400) -> str:
    """The most specific message the endpoint gave, preferring OpenAI's error envelope."""
    try:
        payload = response.json()
    except ValueError:
        return response.text[:limit].strip() or "<empty body>"
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"][:limit]
        if isinstance(error, str):
            return error[:limit]
    return json.dumps(payload)[:limit]


@dataclass
class Completion:
    """One assistant turn as returned by the endpoint."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class InferenceClient:
    """A thin, retrying chat-completions client."""

    endpoint: str = DEFAULT_ENDPOINT
    model: str | None = None
    api_key: str | None = None
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 2048
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = 3
    seed: int | None = 1234
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.endpoint = self.endpoint.rstrip("/")
        self._resolved_model: str | None = None

    # ------------------------------------------------------------------- discovery
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def list_models(self) -> list[str]:
        """Model ids the endpoint serves."""
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.get(f"{self.endpoint}/models", headers=self._headers())
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise InferenceError(f"cannot list models at {self.endpoint}: {exc}") from exc
        return [str(entry.get("id")) for entry in payload.get("data", []) if entry.get("id")]

    def resolve_model(self, *, hint: str | None = None) -> str:
        """Resolve the model id to use, by exact match, substring, or sole candidate."""
        if self._resolved_model:
            return self._resolved_model
        wanted = hint or self.model
        available = self.list_models()
        if not available:
            raise InferenceError(f"{self.endpoint} serves no models")
        if wanted:
            if wanted in available:
                self._resolved_model = wanted
                return wanted
            needle = _normalize(wanted)
            matches = [name for name in available if needle in _normalize(name)]
            if len(matches) == 1:
                self._resolved_model = matches[0]
                return matches[0]
            if len(matches) > 1:
                best = sorted(matches, key=lambda name: (len(name), name))[0]
                self._resolved_model = best
                return best
            raise InferenceError(
                f"model {wanted!r} is not served at {self.endpoint}. Available: "
                + ", ".join(sorted(available))
            )
        if len(available) == 1:
            self._resolved_model = available[0]
            return available[0]
        raise InferenceError(
            f"{self.endpoint} serves {len(available)} models; pass --model to choose one. "
            "Available: " + ", ".join(sorted(available))
        )

    # ------------------------------------------------------------------ completion
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> Completion:
        """One chat completion, retrying transient failures."""
        body: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        f"{self.endpoint}/chat/completions",
                        headers=self._headers(),
                        json=body,
                    )
                if response.status_code in RETRYABLE_STATUS:
                    raise InferenceError(
                        f"{response.status_code} from endpoint: {_error_detail(response)}"
                    )
                if response.status_code >= 400:
                    raise FatalInferenceError(
                        f"{response.status_code} from endpoint: {_error_detail(response)}"
                    )
                return _parse_completion(response.json())
            except FatalInferenceError:
                raise
            except (httpx.HTTPError, InferenceError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 10.0))
        raise InferenceError(f"inference failed after {self.max_retries} attempts: {last_error}")

    def context_window(self) -> dict[str, Any]:
        """What the endpoint says about the context it will actually accept.

        Best-effort and model-agnostic, because the OpenAI schema has no context field
        and every server exposes its own: vLLM puts ``max_model_len`` on the model entry,
        LM Studio serves ``loaded_context_length`` from its native ``/api/v0/models``.
        The distinction matters more than it looks — ``loaded`` is a *server* setting, and
        a model whose architecture allows 262 144 tokens will still reject a 9 000-token
        prompt when it was loaded with 8 192.  ``None`` means the endpoint did not say,
        which is not an error: the episode then simply runs without a preflight.
        """
        found: dict[str, Any] = {"loaded": None, "maximum": None, "source": None}
        resolved = self.resolve_model()
        probes = (
            (f"{self.endpoint}/models", "openai"),
            (f"{self._server_root()}/api/v0/models", "lmstudio"),
        )
        for url, source in probes:
            for entry in self._model_entries(url):
                if str(entry.get("id")) != resolved:
                    continue
                # Deliberately no fallback from ``maximum`` to ``loaded``: LM Studio lists
                # models it has *not* loaded with only ``max_context_length``, and
                # reporting a 262 144-token architecture as the served window would make
                # the preflight pass on a model that is about to be JIT-loaded at 4 096.
                loaded = _first_int(entry, ("loaded_context_length", "max_model_len"))
                maximum = _first_int(entry, ("max_context_length", "context_length"))
                if loaded is None and maximum is None:
                    continue
                return {
                    "loaded": loaded,
                    "maximum": maximum if maximum is not None else loaded,
                    "source": source,
                }
        return found

    def _server_root(self) -> str:
        """The endpoint with a trailing OpenAI path segment removed."""
        root = self.endpoint
        for suffix in ("/v1", "/openai/v1"):
            if root.endswith(suffix):
                return root[: -len(suffix)]
        return root

    def _model_entries(self, url: str) -> list[dict[str, Any]]:
        """Model entries from one discovery URL; an unreachable URL yields nothing."""
        try:
            with httpx.Client(timeout=15.0) as client:
                response = client.get(url, headers=self._headers())
            if response.status_code >= 400:
                return []
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            return []
        data = payload.get("data") if isinstance(payload, dict) else None
        return [entry for entry in (data or []) if isinstance(entry, dict)]

    def identity(self) -> dict[str, Any]:
        """Model identity and a chat-template probe, for the Day-6 bring-up checks."""
        resolved = self.resolve_model()
        probe = self.complete(
            [
                {"role": "system", "content": "Reply with exactly: READY"},
                {"role": "user", "content": "Say READY."},
            ]
        )
        return {
            "endpoint": self.endpoint,
            "requested_model": self.model,
            "resolved_model": resolved,
            "available_models": self.list_models(),
            "probe_reply": probe.content.strip()[:100],
            "probe_finish_reason": probe.finish_reason,
            "chat_template_ok": bool(probe.content.strip()),
            "context_window": self.context_window(),
            "usage": probe.usage,
        }


def context_preflight(
    window: dict[str, Any],
    max_tokens: int,
    *,
    prompt_tokens: int = EPISODE_PROMPT_TOKEN_FLOOR,
    workers: int = 1,
) -> dict[str, Any]:
    """Whether the endpoint's reported context can hold a whole episode.

    ``sufficient`` is ``None`` when the endpoint reports no context length — the check is
    skipped rather than guessed, because most OpenAI-compatible servers say nothing.  It
    is only ``False`` on the endpoint's own numbers, never on an inference of ours.
    """
    required = prompt_tokens + max_tokens
    loaded = window.get("loaded")
    result: dict[str, Any] = {
        "required_tokens": required,
        "reported_tokens": loaded,
        "sufficient": None,
        "advice": "endpoint reports no context length; preflight skipped",
    }
    if not isinstance(loaded, int) or isinstance(loaded, bool):
        return result
    if loaded >= required:
        return {**result, "sufficient": True, "advice": "context is sufficient for one episode"}
    maximum = window.get("maximum")
    has_headroom = isinstance(maximum, int) and maximum > loaded
    headroom = f" the model itself allows {maximum}," if has_headroom else ""
    return {
        **result,
        "sufficient": False,
        "advice": (
            f"the endpoint is serving {loaded} tokens of context but a full "
            f"{EPISODE_PROMPT_TOKEN_FLOOR}-token episode plus a {max_tokens}-token "
            f"completion needs about {required};{headroom} reload the model with a larger "
            f"context. Concurrent workers (--workers {workers}) may also share one "
            "server-side context budget, so lowering --workers is the other lever."
        ),
    }


def _first_int(entry: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    """The first key in ``keys`` whose value is a usable positive integer."""
    for key in keys:
        value = entry.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str) and value.isdigit() and int(value) > 0:
            return int(value)
    return None


def _normalize(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "").replace(".", "").replace("/", "")


def _parse_completion(payload: dict[str, Any]) -> Completion:
    choices = payload.get("choices") or []
    if not choices:
        raise InferenceError(f"response had no choices: {json.dumps(payload)[:200]}")
    choice = choices[0]
    message = choice.get("message") or {}
    return Completion(
        content=str(message.get("content") or ""),
        tool_calls=list(message.get("tool_calls") or []),
        finish_reason=choice.get("finish_reason"),
        usage=dict(payload.get("usage") or {}),
        raw=payload,
    )
