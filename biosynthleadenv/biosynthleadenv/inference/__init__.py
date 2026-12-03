"""Inference clients and the episode rollout loop.

Model and endpoint are configuration, never code: scientific verification is independent
of inference hardware, and the stub client makes every non-live test run with no GPU.
"""

from biosynthleadenv.inference.client import (
    DEFAULT_ENDPOINT,
    Completion,
    FatalInferenceError,
    InferenceClient,
    InferenceError,
)
from biosynthleadenv.inference.rollout import (
    DEFAULT_SYSTEM_PROMPT,
    EpisodeResult,
    prompt_sha256,
    run_episode,
)
from biosynthleadenv.inference.stub import MODEL_ID as STUB_MODEL_ID
from biosynthleadenv.inference.stub import StubClient

__all__ = [
    "DEFAULT_ENDPOINT",
    "DEFAULT_SYSTEM_PROMPT",
    "STUB_MODEL_ID",
    "Completion",
    "EpisodeResult",
    "FatalInferenceError",
    "InferenceClient",
    "InferenceError",
    "StubClient",
    "prompt_sha256",
    "run_episode",
]
