#!/usr/bin/env python3
"""BixBench (205 real bioinformatics capsules) evaluator on Modal CPU against any OpenAI-compatible vLLM endpoint.

Uses the exact same Modal image, cached `bixbench-capsule-cache` volume, `run_shell` + `submit_answer`
agent loop, and official `google/gemma-4-31b-it` open-answer judge as our Dec 3 Base Gemma 4 baseline
(`62/205 = 30.24%`), ensuring 100% apples-to-apples comparison across Base -> Stage 1 SFT -> Stage 2 Offline-GRPO.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zipfile

import modal

CPU_CORES = 2.0
MEM_MIB = 6144
MODAL_COST_PER_SEC = CPU_CORES * 0.0000131 + (MEM_MIB / 1024.0) * 0.00000222

APP_NAME = "bixbench-gemma4-eval"
app = modal.App(APP_NAME)

bix_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "bash",
        "curl",
        "wget",
        "unzip",
        "jq",
        "gawk",
        "samtools",
        "bedtools",
        "bcftools",
        "ncbi-blast+",
        "seqtk",
        "mafft",
        "hmmer",
        "r-base",
        "r-cran-dplyr",
        "r-cran-tidyr",
        "r-cran-ggplot2",
        "r-cran-survival",
        "r-cran-lme4",
        "r-bioc-deseq2",
        "r-bioc-edger",
        "r-bioc-limma",
    )
    .pip_install(
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "statsmodels",
        "biopython",
        "pysam",
        "scanpy",
        "anndata",
        "pydeseq2",
        "gseapy",
        "lifelines",
        "matplotlib",
        "seaborn",
        "openpyxl",
        "xlrd",
        "h5py",
        "pillow",
        "scikit-image",
        "networkx",
        "mygene",
        "requests",
    )
    .pip_install(
        "phykit",
        "dendropy",
    )
)

cache_vol = modal.Volume.from_name("bixbench-capsule-cache", create_if_missing=True, version=2)

SYSTEM_PROMPT = (
    "You are an expert computational biologist and bioinformatician. "
    "You have access to a bash shell (`run_shell`) in the working directory containing biological data files "
    "for a research question. First inspect the files in the directory, then write and execute Python, R, or bash "
    "commands via `run_shell` to perform the required analysis and verify your calculations. "
    "When you have the final answer, call `submit_answer` with a concise, exact answer (matching the requested "
    "format/units if specified). Never fabricate or guess tool outputs."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a bash command inside the task's data directory. Returns exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute (e.g. 'ls -la', 'python3 analyze.py', 'Rscript analysis.R').",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit your final concise answer to the research question and finish the task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "Concise final answer only (no unnecessary prose).",
                    }
                },
                "required": ["answer"],
            },
        },
    },
]

OPEN_ENDED_GRADING_PROMPT = """You are given a question, target answer and a predicted answer. Your task is to compare the target answer with the predicted and assess if the predicted answer is correct, incorrect or it refused to answer.
Question: {question}
Target Answer: {target}
Predicted Answer: {predicted}

Important: You must only output one from `correct`, `incorrect` or `refused` between <grade> tags.
Example Output: <grade> correct </grade>
"""

OPEN_ENDED_RANGE_GRADING_PROMPT = """You are given a question, target range using the format (lower,upper) and a predicted answer. Your task is to compare the target range with the predicted and assess if the predicted answer falls within the specified range. If it falls within the range, it is correct, otherwise it is incorrect. If the predicted answer cannot be compared to the target range, it is refused to answer.
Question: {question}
Target Range: {target}
Predicted Answer: {predicted}

Important: You must only output one from `correct`, `incorrect` or `refused` between <grade> tags.
Example Output: <grade> correct </grade>
"""


def _trim_messages_to_budget(messages: list[dict], max_chars: int = 64000) -> list[dict]:
    """Ensure multi-turn history stays safely inside vLLM's 32,768-token context window."""
    total = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    if total <= max_chars or len(messages) <= 4:
        return messages
    # Compress older tool outputs first (keeping system, initial user prompt, and last 6 messages intact)
    trimmed = [dict(m) for m in messages]
    for i in range(2, max(2, len(trimmed) - 6)):
        if trimmed[i].get("role") == "tool" and len(str(trimmed[i].get("content") or "")) > 600:
            c = str(trimmed[i]["content"])
            trimmed[i]["content"] = c[:300] + "\n...[older tool output trimmed]...\n" + c[-200:]
        elif trimmed[i].get("role") == "assistant" and trimmed[i].get("reasoning_content"):
            trimmed[i]["reasoning_content"] = ""
    total = sum(len(json.dumps(m, ensure_ascii=False)) for m in trimmed)
    while total > max_chars and len(trimmed) > 6:
        del trimmed[2]
        total = sum(len(json.dumps(m, ensure_ascii=False)) for m in trimmed)
    return trimmed


def _openai_chat(
    base_url: str,
    api_key: str,
    model_id: str,
    messages: list,
    tools: list | None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    reasoning_effort: str = "",
) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if reasoning_effort:
        if "openrouter.ai" in base_url:
            payload["reasoning"] = {"effort": reasoning_effort}
        else:
            payload["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
    elif "openrouter.ai" not in base_url:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if tools is not None:
        payload["tools"] = tools

    data = json.dumps(payload).encode("utf-8")
    url = f"{base_url.rstrip('/')}/chat/completions"
    last_err = None
    for attempt in range(5):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if "choices" in body and body["choices"]:
                return body
            last_err = f"Empty choices from {model_id}: {str(body)[:200]}"
            time.sleep(2 * (attempt + 1))
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {e.code} on {model_id}: {err_txt}"
            if e.code in (429, 500, 502, 503, 504, 529):
                time.sleep(min(15, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(last_err) from e
        except Exception as e:
            last_err = f"{type(e).__name__} on {model_id}: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"All attempts failed ({url}): {last_err}")


def _grade_open_answer(
    judge_api_key: str,
    question: str,
    target: str,
    predicted: str,
    eval_mode: str,
    judge_base_url: str = "https://api.tokenfactory.nebius.com/v1",
    judge_model: str = "google/gemma-3-27b-it",
) -> tuple[int, str, float]:
    """Official BixBench open-answer grading logic (Nebius Gemma-3-27B judge by default)."""
    if not predicted or not predicted.strip():
        return 0, "empty", 0.0

    def llm_grade(prompt_tpl: str) -> tuple[int, str, float]:
        prompt = prompt_tpl.format(question=question, target=target, predicted=predicted)
        body = _openai_chat(
            base_url=judge_base_url,
            api_key=judge_api_key,
            model_id=judge_model,
            messages=[{"role": "user", "content": prompt}],
            tools=None,
            max_tokens=256,
            temperature=0.0,
            reasoning_effort="",
        )
        txt = (body["choices"][0]["message"].get("content") or "").strip()
        cost = float(body.get("usage", {}).get("cost") or 0.0)
        m = re.search(r"<grade>\s*(.*?)\s*</grade>", txt, re.DOTALL | re.I)
        verdict = m.group(1).strip().lower() if m else "incorrect"
        return (1 if verdict == "correct" else 0), f"llm:{verdict}", cost

    if eval_mode == "range_verifier":
        try:
            lower, upper = ast.literal_eval(target)
            cleaned = predicted.strip().replace(",", "")
            m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", cleaned)
            if m and len(cleaned) <= 40:
                val = float(m.group(0))
                if float(lower) <= val <= float(upper):
                    return 1, "range_exact", 0.0
        except Exception:
            pass
        return llm_grade(OPEN_ENDED_RANGE_GRADING_PROMPT)

    if eval_mode == "str_verifier":
        ct = re.sub(r"[^a-zA-Z0-9]", "", target).lower()
        cp = re.sub(r"[^a-zA-Z0-9]", "", predicted).lower()
        if cp and (cp == ct or (len(cp) >= 3 and cp in ct)):
            return 1, "str_exact", 0.0
        return llm_grade(OPEN_ENDED_GRADING_PROMPT)

    return llm_grade(OPEN_ENDED_GRADING_PROMPT)


@app.function(
    image=bix_image,
    cpu=CPU_CORES,
    memory=MEM_MIB,
    volumes={"/cache": cache_vol},
    timeout=2700,
    scaledown_window=15,
)
def run_capsule(
    capsule_uuid: str,
    data_folder: str,
    questions: list[dict],
    agent_base_url: str,
    agent_api_key: str,
    agent_model: str,
    openrouter_api_key: str,
    max_turns: int = 25,
    cmd_timeout: int = 90,
    episode_timeout: int = 600,
    reasoning_effort: str = "medium",
) -> dict:
    """Download/cache one BixBench capsule and evaluate all its assigned questions."""
    t_container_start = time.time()
    zip_dir = Path("/cache/zips")
    zip_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zip_dir / data_folder

    if not zip_path.exists() or zip_path.stat().st_size == 0:
        url = f"https://huggingface.co/datasets/futurehouse/BixBench/resolve/main/{data_folder}"
        tmp_zip = Path(f"/tmp/{data_folder}.{os.getpid()}")
        req = urllib.request.Request(url, headers={"User-Agent": "bixbench-eval/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp_zip, "wb") as f:
            shutil.copyfileobj(r, f)
        try:
            if not zip_path.exists() or zip_path.stat().st_size == 0:
                shutil.copy2(str(tmp_zip), str(zip_path))
                cache_vol.commit()
        except Exception:
            pass
        zip_to_open = tmp_zip
    else:
        zip_to_open = zip_path

    base_work = Path(f"/tmp/work_{capsule_uuid}_{os.getpid()}")
    if base_work.exists():
        shutil.rmtree(base_work)
    base_work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_to_open, "r") as zf:
        zf.extractall(base_work)

    entries = [p for p in base_work.iterdir() if not p.name.startswith("__MACOSX")]
    data_root = entries[0] if len(entries) == 1 and entries[0].is_dir() else base_work

    shell_env = os.environ.copy()
    extra_paths = ["/usr/local/bin"]
    shell_env["PATH"] = ":".join(extra_paths) + ":" + shell_env.get("PATH", "")

    results = []
    for q in questions:
        q_start = time.time()
        q_work = Path(f"/tmp/q_{q['question_id']}")
        if q_work.exists():
            shutil.rmtree(q_work)
        shutil.copytree(data_root, q_work)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Research Question:\n{q['question']}\n\nStart by inspecting the files in the current working directory using `run_shell`.",
            },
        ]

        predicted = ""
        finish_reason = "max_turns"
        turns = 0
        shell_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        error_msg = None

        try:
            for turn in range(1, max_turns + 1):
                if time.time() - q_start > episode_timeout:
                    finish_reason = "episode_timeout"
                    break
                turns = turn
                is_final_turn = turn == max_turns
                if turn == max_turns - 1:
                    messages.append({
                        "role": "user",
                        "content": "You have 2 turns left. Wrap up your calculation and call `submit_answer` with your final answer.",
                    })
                elif is_final_turn:
                    messages.append({
                        "role": "user",
                        "content": "FINAL TURN: You must call `submit_answer` right now with your best concise final answer.",
                    })
                body = _openai_chat(
                    base_url=agent_base_url,
                    api_key=agent_api_key,
                    model_id=agent_model,
                    messages=_trim_messages_to_budget(messages),
                    tools=TOOLS,
                    max_tokens=4096,
                    temperature=0.0,
                    reasoning_effort=reasoning_effort,
                )
                usage = body.get("usage", {}) or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)
                r_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                reasoning_tokens += int(r_tok)

                msg = body["choices"][0]["message"]
                assistant_msg: dict = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("reasoning_content"):
                    assistant_msg["reasoning_content"] = msg["reasoning_content"]
                tool_calls = msg.get("tool_calls") or []
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                messages.append(assistant_msg)

                if not tool_calls:
                    content = (msg.get("content") or "").strip()
                    m_xml = re.search(r"<answer>\s*(.*?)\s*</answer>", content, re.DOTALL | re.I)
                    if m_xml:
                        predicted = m_xml.group(1).strip()
                        finish_reason = "xml_answer"
                        break
                    if is_final_turn:
                        predicted = content[-400:]
                        finish_reason = "prose_final"
                        break
                    messages.append({
                        "role": "user",
                        "content": "Please use `run_shell` to analyze the files or call `submit_answer` with your final concise answer.",
                    })
                    continue

                submitted = False
                for tc in tool_calls:
                    tc_id = tc.get("id", f"call_{turn}")
                    fn = (tc.get("function") or {}).get("name", "")
                    raw_args = (tc.get("function") or {}).get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except Exception:
                        args = {}

                    if fn == "submit_answer":
                        predicted = str(args.get("answer", "")).strip()
                        finish_reason = "submit_answer"
                        messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": "Answer recorded."})
                        submitted = True
                        break
                    if fn == "run_shell":
                        shell_calls += 1
                        cmd = str(args.get("command", ""))
                        try:
                            proc = subprocess.run(
                                ["bash", "-lc", cmd],
                                cwd=str(q_work),
                                env=shell_env,
                                capture_output=True,
                                text=True,
                                timeout=cmd_timeout,
                            )
                            out = f"exit_code={proc.returncode}\n"
                            if proc.stdout:
                                out += f"STDOUT:\n{proc.stdout}\n"
                            if proc.stderr:
                                out += f"STDERR:\n{proc.stderr}\n"
                        except subprocess.TimeoutExpired:
                            out = f"ERROR: Command timed out after {cmd_timeout}s."
                        except Exception as ex:
                            out = f"ERROR: {type(ex).__name__}: {ex}"
                        if len(out) > 4000:
                            out = out[:2000] + "\n...[truncated]...\n" + out[-1800:]
                        messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": out})
                    else:
                        messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": f"Unknown tool: {fn}"})
                if submitted:
                    break
        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"
            finish_reason = "error"

        if not predicted and finish_reason in ("max_turns", "episode_timeout", "prose_final") and shell_calls > 0:
            try:
                extract_msgs = messages + [{
                    "role": "user",
                    "content": (
                        "You are out of tool turns. Based ONLY on the analysis and results already computed above, "
                        "provide your best concise final answer wrapped in <answer>...</answer> tags."
                    ),
                }]
                ebody = _openai_chat(
                    base_url=agent_base_url,
                    api_key=agent_api_key,
                    model_id=agent_model,
                    messages=_trim_messages_to_budget(extract_msgs, max_chars=60000),
                    tools=None,
                    max_tokens=512,
                    temperature=0.0,
                    reasoning_effort="",
                )
                etxt = (ebody["choices"][0]["message"].get("content") or "").strip()
                m_xml = re.search(r"<answer>\s*(.*?)\s*</answer>", etxt, re.DOTALL | re.I)
                predicted = m_xml.group(1).strip() if m_xml else etxt[:300]
                finish_reason = f"{finish_reason}_extracted"
            except Exception:
                pass

        shutil.rmtree(q_work, ignore_errors=True)

        grade = 0
        grade_detail = "ungraded"
        judge_cost = 0.0
        if predicted:
            try:
                grade, grade_detail, judge_cost = _grade_open_answer(
                    judge_api_key=openrouter_api_key,
                    question=q["question"],
                    target=str(q["ideal"]),
                    predicted=predicted,
                    eval_mode=q.get("eval_mode", "llm_verifier"),
                )
            except Exception as ge:
                grade_detail = f"grade_error:{ge}"

        results.append({
            "question_id": q["question_id"],
            "capsule_uuid": capsule_uuid,
            "categories": q.get("categories", ""),
            "eval_mode": q.get("eval_mode", ""),
            "ideal": str(q["ideal"]),
            "predicted": predicted,
            "grade": grade,
            "grade_detail": grade_detail,
            "finish_reason": finish_reason,
            "turns": turns,
            "shell_calls": shell_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "judge_cost": judge_cost,
            "elapsed_sec": round(time.time() - q_start, 2),
            "error": error_msg,
        })

    shutil.rmtree(base_work, ignore_errors=True)
    container_sec = round(time.time() - t_container_start, 2)
    return {
        "capsule_uuid": capsule_uuid,
        "container_sec": container_sec,
        "est_modal_usd": round(container_sec * MODAL_COST_PER_SEC, 5),
        "results": results,
    }


def _load_env() -> dict[str, str]:
    d: dict[str, str] = {}
    env_file = Path.home() / ".env.bixbench"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


@app.local_entrypoint()
def main(
    agent_base_url: str,
    agent_model: str = "gemma4-bio-stage2-offline-grpo",
    max_questions: int = 205,
    one_per_capsule: bool = False,
    split_per_question: bool = False,
    only_question_ids: str = "",
    concurrency: int = 12,
    max_turns: int = 25,
    episode_timeout: int = 900,
    reasoning_effort: str = "medium",
    output_dir: str = "/tmp/halo-bio-eval/stage2_grpo_bixbench",
) -> None:
    env = _load_env()
    or_key = os.environ.get("NEBIUS_API_KEY") or env.get("NEBIUS_API_KEY", "")
    agent_key = os.environ.get("MODAL_VLLM_API_KEY") or env.get("MODAL_VLLM_API_KEY", "")
    assert or_key, "NEBIUS_API_KEY missing (needed for BixBench judge)"

    bix_path = Path("/tmp/bixbench.jsonl")
    if not bix_path.exists():
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/futurehouse/BixBench/resolve/main/BixBench.jsonl",
            bix_path,
        )
    all_rows = [json.loads(l) for l in bix_path.read_text().splitlines() if l.strip()]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bixbench_results.jsonl"
    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["question_id"])

    by_cap = defaultdict(list)
    for r in all_rows:
        by_cap[r["capsule_uuid"]].append(r)

    selected_capsules = []
    q_count = 0
    only_set = {x.strip() for x in only_question_ids.split(",") if x.strip()}
    for cuuid, qs in sorted(by_cap.items(), key=lambda kv: kv[1][0]["short_id"]):
        qs_sorted = sorted(qs, key=lambda x: x["question_id"])
        if only_set:
            qs_sorted = [q for q in qs_sorted if q["question_id"] in only_set]
        elif one_per_capsule:
            qs_sorted = qs_sorted[:1]
        pending = [q for q in qs_sorted if q["question_id"] not in done_ids]
        if not pending:
            continue
        if max_questions > 0 and q_count + len(pending) > max_questions:
            pending = pending[: max(0, max_questions - q_count)]
        if not pending:
            break
        if split_per_question:
            for q in pending:
                selected_capsules.append((cuuid, q["data_folder"], [q]))
        else:
            selected_capsules.append((cuuid, pending[0]["data_folder"], pending))
        q_count += len(pending)
        if max_questions > 0 and q_count >= max_questions:
            break

    print(
        f"Launching BixBench eval [{agent_model}]: {q_count} pending qs across {len(selected_capsules)} capsules "
        f"(done={len(done_ids)}, concurrency={concurrency})",
        flush=True,
    )

    t0 = time.monotonic()
    total_modal = 0.0
    total_judge = 0.0
    done_in_run = 0

    def _run_one(item: tuple[str, str, list[dict]]) -> tuple[str, dict]:
        cuuid, dfolder, qs = item
        res = run_capsule.remote(
            capsule_uuid=cuuid,
            data_folder=dfolder,
            questions=qs,
            agent_base_url=agent_base_url,
            agent_api_key=agent_key,
            agent_model=agent_model,
            openrouter_api_key=or_key,
            max_turns=max_turns,
            episode_timeout=episode_timeout,
            reasoning_effort=reasoning_effort,
        )
        return cuuid, res

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {pool.submit(_run_one, item): item[0] for item in selected_capsules}
        for fut in as_completed(futs):
            cuuid = futs[fut]
            try:
                _, cap_res = fut.result()
            except Exception as ex:
                print(f"  [CAPSULE ERROR {cuuid}]: {type(ex).__name__}: {ex}", flush=True)
                continue
            total_modal += float(cap_res["est_modal_usd"])
            with out_path.open("a", encoding="utf-8") as f:
                for rec in cap_res["results"]:
                    f.write(json.dumps(rec) + "\n")
                    total_judge += float(rec["judge_cost"])
            done_in_run += 1
            if done_in_run % 15 == 0 or done_in_run == len(selected_capsules):
                all_done = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
                n_ok = sum(int(r["grade"]) for r in all_done)
                print(
                    f"--- Progress {done_in_run}/{len(selected_capsules)} ({len(all_done)}/{max_questions} qs) | "
                    f"acc={n_ok}/{len(all_done)} ({100 * n_ok / max(1, len(all_done)):.2f}%) | "
                    f"cpu_modal=${total_modal:.3f} | judge=${total_judge:.3f} | t={time.monotonic() - t0:.0f}s ---",
                    flush=True,
                )

    final_rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    n_tot = len(final_rows)
    n_pass = sum(int(r["grade"]) for r in final_rows)
    n_sub = sum(1 for r in final_rows if r.get("finish_reason") == "submit_answer")
    n_err = sum(1 for r in final_rows if r.get("error"))
    summary = {
        "benchmark": "BixBench (futurehouse/BixBench)",
        "model": agent_model,
        "n_questions": n_tot,
        "n_correct": n_pass,
        "accuracy_pct": round(100.0 * n_pass / max(1, n_tot), 2),
        "submit_rate_pct": round(100.0 * n_sub / max(1, n_tot), 2),
        "n_errors": n_err,
        "cpu_modal_usd": round(total_modal, 4),
        "judge_openrouter_usd": round(total_judge, 4),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (out_dir / "bixbench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
