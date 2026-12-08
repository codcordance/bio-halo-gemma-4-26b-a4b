#!/usr/bin/env python3
"""Resumable CPU-only White Circle offline-GRPO trajectory scorer for multi-turn tool-use rollouts.

Formats each rollout as a compact 2-event conversation (`e0`: task prompt, `e1`: full structured
multi-turn assistant transcript including reasoning, tool calls, tool outputs, and final submission)
so White Circle's `applies_to="output"` policies evaluate the ENTIRE multi-turn scientific trace
holistically in a single verdict while staying smoothly inside White Circle's 10 events/sec cap.

Scoring matches Halo 1.3.0's exact formula (`halo/rewards/scorers/whitecircle.py`):
    score = 1.0 - (n_violated_policies / n_listed_policies)
Preserves `verifier_rewards` and `grades` untouched for `blend_whitecircle_rewards.py`.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time
import uuid
from typing import Any

import yaml
from whitecircle import AsyncWhiteCircle, Event


def render_prompt_text(prompt: list[dict[str, Any]], max_chars: int = 12000) -> str:
    parts = []
    for m in prompt:
        role = str(m.get("role") or "user").upper()
        txt = str(m.get("content") or "").strip()
        if txt:
            parts.append(f"[{role}]\n{txt}")
    joined = "\n\n".join(parts)
    if len(joined) > max_chars:
        return joined[: max_chars - 60] + "\n...[prompt truncated]..."
    return joined


def render_trajectory_transcript(completion: list[dict[str, Any]], max_chars: int = 24000) -> str:
    """Render a multi-turn assistant/tool trajectory into a clean holistic transcript for White Circle."""
    parts: list[str] = []
    turn_idx = 0
    for m in completion:
        role = m.get("role")
        if role == "assistant":
            turn_idx += 1
            block = [f"=== ASSISTANT TURN {turn_idx} ==="]
            rc = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
            if rc:
                block.append(f"[Reasoning]\n{rc[:1200]}")
            tcs = m.get("tool_calls") or []
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                fname = fn.get("name") or "tool"
                fargs = fn.get("arguments")
                if not isinstance(fargs, str):
                    fargs = json.dumps(fargs or {}, ensure_ascii=False)
                block.append(f"[Tool Call: {fname}]\n{fargs[:2500]}")
            txt = str(m.get("content") or "").strip()
            if txt:
                block.append(f"[Assistant Text]\n{txt[:2000]}")
            parts.append("\n".join(block))
        elif role == "tool":
            tname = m.get("name") or "tool"
            txt = str(m.get("content") or "").strip()
            parts.append(f"[Tool Output ({tname})]\n{txt[:2000]}")
        elif role == "user":
            txt = str(m.get("content") or "").strip()
            parts.append(f"[Environment Nudge]\n{txt[:600]}")

    transcript = "\n\n".join(parts)
    if len(transcript) > max_chars:
        head = transcript[: max_chars // 2]
        tail = transcript[-(max_chars // 2 - 80) :]
        transcript = head + "\n\n...[middle turns truncated]...\n\n" + tail
    return transcript


class RateLimiter:
    """Simple async token-bucket limiter pacing requests smoothly below White Circle's 10 events/sec cap."""

    def __init__(self, requests_per_sec: float) -> None:
        self._interval = 1.0 / max(0.1, requests_per_sec)
        self._lock = asyncio.Lock()
        self._next_time = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                await asyncio.sleep(self._next_time - now)
                now = time.monotonic()
            self._next_time = now + self._interval


async def score_completion(
    client: AsyncWhiteCircle,
    limiter: RateLimiter,
    sem: asyncio.Semaphore,
    prompt_text: str,
    completion: list[dict[str, Any]],
    policy_ids: list[str],
) -> tuple[float | None, dict[str, bool], str | None]:
    transcript = render_trajectory_transcript(completion)
    if not transcript.strip():
        return 0.0, {}, "empty_completion"

    events = [
        Event(event_id="e0", type="message", role="user", content=prompt_text),
        Event(event_id="e1", type="message", role="assistant", content=transcript),
    ]
    session = uuid.uuid4().hex

    last_err = None
    for attempt in range(5):
        await limiter.acquire()
        async with sem:
            try:
                batch = await client.events.check_many(events, external_session_id=session)
                target = next((r for r in batch.results if r.event_id == "e1"), None)
                if target is None:
                    last_err = "missing_e1"
                elif target.status != "completed" or target.flagged is None:
                    last_err = f"status={target.status}:{target.note}"
                elif not target.policies:
                    last_err = f"no_policies:{target.note}"
                else:
                    read = {pid: bool(target.policies[pid].flagged) for pid in policy_ids if pid in target.policies}
                    if len(read) != len(policy_ids):
                        last_err = f"missing_policies:{len(read)}/{len(policy_ids)}"
                    else:
                        score = round(1.0 - sum(read.values()) / len(read), 6)
                        return score, read, None
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
        await asyncio.sleep(min(10.0, 1.5 * (2**attempt)))
    return None, {}, last_err


async def run_scoring(args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    term = cfg["rewards"][0]
    env_id = term["environment_id"]
    policy_ids = list(term["policies"])
    region = term.get("region", "us")

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY not set")

    all_rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.pilot_per_domain > 0:
        by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        selected = []
        for r in all_rows:
            d = r.get("domain", "other")
            if len(by_dom[d]) < args.pilot_per_domain:
                by_dom[d].append(r)
                selected.append(r)
        all_rows = selected

    done_keys: set[str] = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file() and not args.overwrite:
        with args.output.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                done_keys.add(f"{r.get('domain')}::{r.get('task_id')}")
    elif args.overwrite and args.output.is_file():
        args.output.unlink()

    pending = [r for r in all_rows if f"{r.get('domain')}::{r.get('task_id')}" not in done_keys]
    print(
        f"White Circle scorer: total={len(all_rows)} already_done={len(done_keys)} pending={len(pending)} "
        f"rps={args.rps} concurrency={args.concurrency} env={env_id}",
        flush=True,
    )

    limiter = RateLimiter(args.rps)
    sem = asyncio.Semaphore(args.concurrency)
    policy_hits: Counter[str] = Counter()
    dom_stats: dict[str, Counter[str]] = defaultdict(Counter)
    err_samples: Counter[str] = Counter()
    t0 = time.monotonic()

    async with AsyncWhiteCircle(
        api_key=api_key,
        environment_id=env_id,
        region=region,
        timeout=90.0,
        max_retries=3,
    ) as client:
        batch_size = 6
        with args.output.open("a", encoding="utf-8") as fout:
            for bstart in range(0, len(pending), batch_size):
                batch = pending[bstart : bstart + batch_size]
                tasks = []
                idx_map = []
                for gi, row in enumerate(batch):
                    ptxt = render_prompt_text(row["prompt"])
                    for ci, comp in enumerate(row["completions"]):
                        tasks.append(score_completion(client, limiter, sem, ptxt, comp, policy_ids))
                        idx_map.append((gi, ci))

                results = await asyncio.gather(*tasks)
                per_group: dict[int, list[tuple[int, float | None, dict[str, bool], str | None]]] = defaultdict(list)
                for (gi, ci), (sc, flags, err) in zip(idx_map, results):
                    per_group[gi].append((ci, sc, flags, err))

                for gi, row in enumerate(batch):
                    dom = row.get("domain", "other")
                    kept_comps = []
                    kept_wc_rewards = []
                    kept_ver_rewards = []
                    kept_grades = []
                    ver_list = row.get("verifier_rewards") or row.get("rewards")
                    grade_list = row.get("grades") or [1 if v >= 0.5 else 0 for v in ver_list]
                    for ci, sc, flags, err in sorted(per_group[gi]):
                        if sc is None:
                            dom_stats[dom]["dropped_err"] += 1
                            err_samples[str(err)] += 1
                            continue
                        kept_comps.append(row["completions"][ci])
                        kept_wc_rewards.append(sc)
                        kept_ver_rewards.append(ver_list[ci])
                        kept_grades.append(grade_list[ci])
                        dom_stats[dom]["scored"] += 1
                        if sc < 1.0:
                            dom_stats[dom]["flagged"] += 1
                        if grade_list[ci] == 1:
                            dom_stats[dom]["pass_scored"] += 1
                            if sc < 1.0:
                                dom_stats[dom]["pass_flagged"] += 1
                        else:
                            dom_stats[dom]["fail_scored"] += 1
                            if sc < 1.0:
                                dom_stats[dom]["fail_flagged"] += 1
                        for pid, hit in flags.items():
                            if hit:
                                policy_hits[pid] += 1

                    if kept_comps:
                        out_row = {
                            **row,
                            "completions": kept_comps,
                            "rewards": kept_wc_rewards,
                            "verifier_rewards": kept_ver_rewards,
                            "grades": kept_grades,
                        }
                        fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                fout.flush()
                done_now = min(bstart + batch_size, len(pending))
                elapsed = time.monotonic() - t0
                rate = done_now / max(0.1, elapsed)
                eta = (len(pending) - done_now) / max(1e-4, rate)
                print(
                    f"  [{done_now}/{len(pending)}] elapsed={elapsed:.0f}s eta={eta/60:.1f}m "
                    f"scored={sum(c['scored'] for c in dom_stats.values())} "
                    f"flagged={sum(c['flagged'] for c in dom_stats.values())} "
                    f"errs={sum(c['dropped_err'] for c in dom_stats.values())}",
                    flush=True,
                )

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "policy_hits": dict(policy_hits),
        "by_domain": {d: dict(c) for d, c in sorted(dom_stats.items())},
        "top_errors": err_samples.most_common(5),
    }
    print("SUMMARY=" + json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Offline-GRPO JSONL with White Circle policies.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rps", type=float, default=3.8, help="Completions/sec (2 events each -> 7.6 events/sec < 10 cap).")
    parser.add_argument("--pilot-per-domain", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_scoring(args))


if __name__ == "__main__":
    main()
