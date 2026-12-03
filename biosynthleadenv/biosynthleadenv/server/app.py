"""The environment server.

RetroEnv-style lifecycle: create a session for a task, step it with tool calls, read the
scored report.  ``POST /v1/verify`` is the direct scoring path the equivalence tests
compare the stepped path against.

Concurrency: COBRApy models are not thread-safe, so every model-touching request is
serialised behind one lock in this process.  Parallelism lives in the eval runner, which
uses a process pool with one environment per worker (see
:mod:`biosynthleadenv.eval.pool`).  Measured episodes/minute is published by
``biosynthlead eval`` rather than assumed here.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from biosynthleadenv import __version__
from biosynthleadenv.env import Environment
from biosynthleadenv.session.protocol import ToolCall
from biosynthleadenv.session.session import Session
from biosynthleadenv.tasks.store import TaskStoreError
from biosynthleadenv.tools.schemas import openai_tools
from biosynthleadenv.verifier.types import Submission

MAX_SESSIONS = 256


class CreateSessionRequest(BaseModel):
    """Create a session for one task."""

    task_id: str = Field(..., description="Task id from a generated split.")
    split: str | None = Field(None, description="Optional split hint.")


class ToolCallModel(BaseModel):
    """One tool call, in OpenAI shape or flattened."""

    id: str | None = None
    name: str | None = None
    arguments: dict[str, Any] | str | None = None
    function: dict[str, Any] | None = None

    def to_tool_call(self, index: int) -> ToolCall:
        if self.function:
            return ToolCall.from_openai({"id": self.id, "function": self.function}, index)
        return ToolCall.from_openai(
            {"id": self.id, "function": {"name": self.name, "arguments": self.arguments}}, index
        )


class StepRequest(BaseModel):
    """One assistant turn."""

    tool_calls: list[ToolCallModel] = Field(default_factory=list)
    assistant_text: str | None = None


class VerifyRequest(BaseModel):
    """Score a submission directly, with no session."""

    task_id: str
    split: str | None = None
    submission: dict[str, Any] | None = None


def create_app(
    *,
    release: str = "v1",
    tasks_dir: str = "tasks",
    verify_assets: bool = False,
) -> FastAPI:
    """Build the environment server."""
    environment = Environment.load(
        release=release, tasks_dir=tasks_dir, verify_assets=verify_assets
    )
    sessions: dict[str, Session] = {}
    lock = threading.Lock()

    app = FastAPI(
        title="BioSynthLeadEnv",
        version=__version__,
        description=(
            "A verifiable environment for biosynthetic lead design. Rung "
            f"{environment.manifest['rung']}; asset release {release}."
        ),
    )

    def _task(task_id: str, split: str | None):
        try:
            return environment.task(task_id, split=split)
        except TaskStoreError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "sessions": len(sessions)}

    @app.get("/v1/info")
    def info() -> dict[str, Any]:
        return {
            "version": __version__,
            "release": environment.release.release,
            "rung": str(environment.manifest["rung"]),
            "rung_reason": str(environment.manifest.get("rung_reason", "")),
            "catalog_size": len(environment.release.reactions),
            "splits": environment.available_splits(),
            "fingerprint": environment.fingerprint(),
            "report_header": environment.report_header(),
        }

    @app.get("/v1/tools")
    def tools() -> dict[str, Any]:
        return {"tools": openai_tools()}

    @app.get("/v1/tasks/{split}")
    def list_split(split: str) -> dict[str, Any]:
        try:
            records = environment.tasks(split)
        except TaskStoreError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "split": split,
            "count": len(records),
            "task_ids": [record.task_id for record in records],
            "underpowered": any(record.private.underpowered for record in records),
        }

    @app.post("/v1/sessions")
    def create_session(request: CreateSessionRequest) -> dict[str, Any]:
        if len(sessions) >= MAX_SESSIONS:
            raise HTTPException(status_code=429, detail="too many open sessions")
        task = _task(request.task_id, request.split)
        session = environment.make_session(task)
        session.session_id = uuid.uuid4().hex
        sessions[session.session_id] = session
        return {"session_id": session.session_id, "observation": session.observation()}

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"unknown session {session_id}")
        return {
            "session_id": session_id,
            "task_id": session.task.task_id,
            "budget": session.budget.to_dict(),
            "terminated": session.terminated,
            "calls": session.call_log,
            "report": session.report.to_dict() if session.report else None,
        }

    @app.post("/v1/sessions/{session_id}/step")
    def step(session_id: str, request: StepRequest) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"unknown session {session_id}")
        calls = [call.to_tool_call(index) for index, call in enumerate(request.tool_calls)]
        with lock:
            outcome = session.handle_turn(calls, assistant_text=request.assistant_text)
            payload = {
                "session_id": session_id,
                "results": [result.to_dict() for result in outcome.results],
                "messages": outcome.messages(),
                "terminated": outcome.terminated or session.terminated,
                "budget": session.budget.to_dict(),
            }
            if session.terminated:
                payload["summary"] = session.summary()
                payload["report"] = session.finalize().to_dict()
        return payload

    @app.delete("/v1/sessions/{session_id}")
    def close_session(session_id: str) -> dict[str, Any]:
        session = sessions.pop(session_id, None)
        if session is None:
            raise HTTPException(status_code=404, detail=f"unknown session {session_id}")
        with lock:
            summary = session.summary()
        return {"session_id": session_id, "summary": summary}

    @app.post("/v1/verify")
    def verify(request: VerifyRequest) -> dict[str, Any]:
        task = _task(request.task_id, request.split)
        submission = None
        if request.submission is not None:
            try:
                submission = Submission.from_dict(request.submission)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        with lock:
            report = environment.verifier.verify(task, submission)
        return report.to_dict()

    return app


app = None  # populated by `biosynthlead serve`
