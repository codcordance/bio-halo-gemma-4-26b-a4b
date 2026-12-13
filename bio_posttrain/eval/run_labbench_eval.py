#!/usr/bin/env python3
"""High-concurrency LAB-Bench text-only evaluator (CloningScenarios, ProtocolQA, SeqQA, LitQA2, DbQA).

Evaluates any OpenAI-compatible vLLM endpoint against official `futurehouse/lab-bench` parquet
splits using deterministic seeded option shuffling (standard LAB-Bench MCQ format including
the explicit "Insufficient information to answer the question" abstain option).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any
import urllib.error
import urllib.request

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

DEFAULT_SUBSETS = ("CloningScenarios", "ProtocolQA", "SeqQA", "LitQA2", "DbQA")
ABSTAIN_OPTION = "Insufficient information to answer the question."

SYSTEM_PROMPT = (
    "You are an expert molecular biologist and scientific researcher. "
    "Read the multiple-choice question carefully, reason concisely, and finish your response "
    "with `[ANSWER]<LETTER>[/ANSWER]` where <LETTER> is the single uppercase letter of the best choice."
)


def load_labbench_items(subsets: list[str], seed: int = 42, max_per_subset: int = 0) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for sub in subsets:
        p = hf_hub_download("futurehouse/lab-bench", f"{sub}/train-00000-of-00001.parquet", repo_type="dataset")
        t = pq.read_table(p)
        rows = t.to_pylist()
        if max_per_subset > 0 and len(rows) > max_per_subset:
            rng_sub = random.Random(seed + hash(sub) % 10000)
            rows = rng_sub.sample(rows, max_per_subset)
        for idx, r in enumerate(rows):
            rng = random.Random(f"{seed}:{sub}:{r.get('id', idx)}")
            ideal = str(r["ideal"]).strip()
            distractors = [str(x).strip() for x in (r.get("distractors") or []) if str(x).strip()]
            choices = [ideal] + distractors
            if ABSTAIN_OPTION not in choices:
                choices.append(ABSTAIN_OPTION)
            rng.shuffle(choices)
            letters = [chr(ord("A") + i) for i in range(len(choices))]
            gold_letter = letters[choices.index(ideal)]
            abstain_letter = letters[choices.index(ABSTAIN_OPTION)]

            q_parts = []
            if r.get("protocol"):
                q_parts.append(f"Protocol:\n{str(r['protocol']).strip()}")
            q_parts.append(f"Question:\n{str(r['question']).strip()}")
            opt_lines = "\n".join(f"{ltr}) {txt}" for ltr, txt in zip(letters, choices))
            user_prompt = "\n\n".join(q_parts) + f"\n\nChoices:\n{opt_lines}\n\nProvide your final answer as `[ANSWER]<LETTER>[/ANSWER]`."

            items.append(
                {
                    "id": str(r.get("id", f"{sub}_{idx}")),
                    "subset": sub,
                    "gold_letter": gold_letter,
                    "abstain_letter": abstain_letter,
                    "valid_letters": letters,
                    "user_prompt": user_prompt,
                }
            )
    return items


def parse_letter(text: str, valid_letters: list[str]) -> str | None:
    if not text:
        return None
    m = re.findall(r"\[ANSWER\]\s*([A-Z])\s*\[/ANSWER\]", text.upper())
    if m and m[-1] in valid_letters:
        return m[-1]
    m2 = re.findall(r"(?:ANSWER|CHOICE)\s*[:\-]?\s*\(?([A-Z])\)?\b", text.upper())
    if m2 and m2[-1] in valid_letters:
        return m2[-1]
    m3 = re.findall(r"\b([A-Z])\b", text.strip().upper())
    if m3 and m3[-1] in valid_letters:
        return m3[-1]
    return None


def eval_one(
    item: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    seed: int,
    thinking_token_budget: int = 0,
) -> dict[str, Any]:
    is_openai = "api.openai.com" in base_url
    is_mistral = "api.mistral.ai" in base_url
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["user_prompt"]},
        ],
        ("max_completion_tokens" if is_openai else "max_tokens"): max_tokens,
        ("random_seed" if is_mistral else "seed"): seed,
    }
    if is_openai:
        eff = "none" if reasoning_effort in ("off", "none", "") else reasoning_effort
        payload["reasoning_effort"] = eff
        if eff == "none":
            payload["temperature"] = temperature
    elif is_mistral:
        payload["temperature"] = temperature
        eff = "none" if reasoning_effort in ("off", "none") else reasoning_effort
        if eff:
            payload["reasoning_effort"] = eff
    else:
        payload["temperature"] = temperature
        if reasoning_effort == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        elif reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
            if thinking_token_budget > 0:
                payload["thinking_token_budget"] = thinking_token_budget

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = None
    content = ""
    for attempt in range(4):
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=480) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            raw_c = msg.get("content")
            if isinstance(raw_c, list):
                content = "".join(b.get("text", "") for b in raw_c if isinstance(b, dict) and b.get("type") == "text").strip()
            else:
                content = (raw_c or "").strip()
            last_err = None
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            time.sleep(min(10, 2 ** (attempt + 1)))

    pred = parse_letter(content, item["valid_letters"])
    correct = int(pred == item["gold_letter"])
    abstained = int(pred == item["abstain_letter"])
    return {
        "id": item["id"],
        "subset": item["subset"],
        "gold": item["gold_letter"],
        "pred": pred,
        "correct": correct,
        "abstained": abstained,
        "error": last_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model on text-only LAB-Bench subsets.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-env", default="MODAL_VLLM_API_KEY")
    parser.add_argument("--subsets", default=",".join(DEFAULT_SUBSETS))
    parser.add_argument("--max-per-subset", type=int, default=0, help="0 = all questions.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--thinking-token-budget", type=int, default=0, help="vLLM thinking_token_budget (0=disabled).")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    items = load_labbench_items(subsets, seed=args.seed, max_per_subset=args.max_per_subset)
    t0 = time.monotonic()
    print(f"Running LAB-Bench ({len(items)} items across {subsets}, conc={args.concurrency})...", flush=True)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(
                eval_one,
                it,
                args.base_url,
                api_key,
                args.model,
                args.temperature,
                args.max_tokens,
                args.reasoning_effort,
                args.seed,
                args.thinking_token_budget,
            )
            for it in items
        ]
        for idx_done, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx_done % 100 == 0 or idx_done == len(items):
                n_ok = sum(r["correct"] for r in results)
                n_none = sum(1 for r in results if r["pred"] is None)
                print(
                    f"  [LAB-Bench {args.reasoning_effort} T={args.temperature} tb={args.thinking_token_budget}] {idx_done}/{len(items)} "
                    f"({time.monotonic()-t0:.0f}s) | acc={100.0*n_ok/idx_done:.1f}% | none={n_none}",
                    flush=True,
                )

    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_sub[r["subset"]].append(r)

    sub_summary = {}
    for sub in subsets:
        rs = by_sub[sub]
        n = len(rs)
        acc = 100.0 * sum(r["correct"] for r in rs) / max(1, n)
        cov = 100.0 * sum(1 - r["abstained"] for r in rs) / max(1, n)
        answered = [r for r in rs if not r["abstained"]]
        prec = 100.0 * sum(r["correct"] for r in answered) / max(1, len(answered))
        sub_summary[sub] = {
            "n": n,
            "accuracy_pct": round(acc, 2),
            "precision_pct": round(prec, 2),
            "coverage_pct": round(cov, 2),
            "errors": sum(1 for r in rs if r["error"]),
        }

    overall_acc = 100.0 * sum(r["correct"] for r in results) / max(1, len(results))
    macro_acc = sum(v["accuracy_pct"] for v in sub_summary.values()) / max(1, len(sub_summary))
    summary = {
        "model": args.model,
        "seed": args.seed,
        "total_items": len(results),
        "overall_accuracy_pct": round(overall_acc, 2),
        "macro_accuracy_pct": round(macro_acc, 2),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "by_subset": sub_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "labbench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output_dir / "labbench_rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
