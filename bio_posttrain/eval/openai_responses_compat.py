"""Minimal adapter translating OpenAI Chat Completions (messages + tools) to /v1/responses."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


def _to_responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": m.get("tool_call_id") or "call_0",
                "output": str(m.get("content") or ""),
            })
        elif role == "assistant":
            txt = m.get("content")
            if isinstance(txt, str) and txt.strip():
                items.append({"role": "assistant", "content": txt})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args)
                items.append({
                    "type": "function_call",
                    "call_id": tc.get("id") or "call_0",
                    "name": fn.get("name", ""),
                    "arguments": args,
                })
        else:
            items.append({"role": role, "content": str(m.get("content") or "")})
    return items


def _to_responses_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    out = []
    for t in tools:
        if t.get("type") == "function" and "function" in t:
            fn = t["function"]
            out.append({
                "type": "function",
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        else:
            out.append(t)
    return out


def responses_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_tokens: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Call OpenAI /v1/responses and return a Chat-Completions-shaped response dict."""
    payload: dict[str, Any] = {
        "model": model,
        "input": _to_responses_input(messages),
        "max_output_tokens": max_tokens,
        "reasoning": {"effort": reasoning_effort},
    }
    rtools = _to_responses_tools(tools)
    if rtools:
        payload["tools"] = rtools
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    url = f"{base_url.rstrip('/')}/responses"
    data = json.dumps(payload).encode("utf-8")
    last_err = ""
    for attempt in range(5):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for item in body.get("output") or []:
                itype = item.get("type")
                if itype == "message":
                    for part in item.get("content") or []:
                        if part.get("type") in ("output_text", "text") and part.get("text"):
                            text_parts.append(part["text"])
                elif itype == "function_call":
                    tool_calls.append({
                        "id": item.get("call_id") or item.get("id") or f"call_{len(tool_calls)}",
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": item.get("arguments", "{}"),
                        },
                    })
            msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            return {"choices": [{"message": msg}], "usage": body.get("usage", {})}
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {e.code}: {err_txt}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(15, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(last_err) from e
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Responses API failed: {last_err}")
