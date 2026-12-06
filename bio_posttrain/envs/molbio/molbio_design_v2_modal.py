"""
MolBio-Design-RL v2: Calibrated Multi-Turn Molecular & Synthetic Biology Design Suite (4 Envs)
Key v2 upgrade from empirical v1 calibration:
  - Gives the agent a real `run_python` Biopython/NumPy/SciPy sandbox (reading `task_data.json`)
    alongside `evaluate_design` (budget=4 strict wet-lab validations) and `submit_design`!
  - Tight biophysical tolerances calibrated so Gemma 4 26B-A4B must write real sequence/biophysics
    search/optimization algorithms (NN Tm + 3'-dimer + off-target scan, CAI + sliding GC + restriction
    site removal, Eisenberg hydrophobic moment + instability index + charge/pI optimization,
    SpCas9 PAM + off-target + synonymous PAM-disrupting HDR donor!).
"""

import importlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

import modal

app = modal.App("molbio-design-rl-v2")

BASE = str(Path(__file__).resolve().parents[1])
CPU_COST_PER_SEC = 2.0 * 0.0000131 + 4.0 * 0.00000222

molbio_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("biopython", "numpy", "scipy")
    .add_local_file(f"{BASE}/molbio/molbio_design_modal.py", remote_path="/root/molbio_core.py")
    .add_local_file(f"{BASE}/molbio/molbio_remy_v3.py", remote_path="/root/molbio_remy_v3.py")
    .add_local_file(f"{BASE}/molbio/molbio_remy_v4.py", remote_path="/root/molbio_remy_v4.py")
    .add_local_file(f"{BASE}/molbio/molbio_remy_v5.py", remote_path="/root/molbio_remy_v5.py")
    .add_local_file(f"{BASE}/molbio/molbio_remy_v6.py", remote_path="/root/molbio_remy_v6.py")
)

SYSTEM_PROMPT = (
    "You are an expert molecular biologist and synthetic biology engineer. "
    "The task inputs (template DNA, target protein, parent peptide, background off-targets, codon weights) are saved in `task_data.json` in your working directory.\n"
    "Tools:\n"
    "1. `run_python(code)`: execute Python (with `biopython`, `numpy`, `scipy`, `json`, `re`) in the working directory to analyze sequences, compute biophysics, and optimize candidate designs.\n"
    "2. `evaluate_design(design_json)`: run the official wet-lab compliance verifier on a candidate JSON design (STRICT budget = 4 evaluations).\n"
    "3. `submit_design(design_json)`: submit your final verified design JSON.\n"
    "Be disciplined: write clean Python to verify ALL constraints locally before spending `evaluate_design` calls, then submit promptly once `all_pass: true`."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a Python script inside the task working directory containing `task_data.json`. Returns exit_code, stdout, stderr.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python 3 source code to run."}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_design",
            "description": "Validate candidate design_json against all official biophysical/sequence gates (budget: 4 calls).",
            "parameters": {
                "type": "object",
                "properties": {"design_json": {"type": "string", "description": "JSON string with design fields."}},
                "required": ["design_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_design",
            "description": "Submit your final verified design_json and finish.",
            "parameters": {
                "type": "object",
                "properties": {"design_json": {"type": "string", "description": "Final JSON string."}},
                "required": ["design_json"],
            },
        },
    },
]


def _chat_completion(base_url, api_key, model, messages, tools, temperature, max_tokens, reasoning_effort):
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort and "openrouter.ai" in base_url:
        payload["reasoning"] = {"effort": reasoning_effort}
    elif reasoning_effort and ("modal.run" in base_url or "localhost" in base_url):
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
    data = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(5):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = json.loads(r.read().decode("utf-8"))
            if body.get("choices"):
                return body
            last_err = f"Empty choices: {str(body)[:200]}"
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {e.code}: {err_txt}"
            if e.code in (429, 500, 502, 503, 504, 529):
                time.sleep(min(15, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_err)


@app.function(image=molbio_image, cpu=2.0, memory=4096, timeout=900, scaledown_window=15)
def run_molbio_v2_task(
    env_name: str,
    difficulty: int,
    seed: int,
    n_rollouts: int,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.7,
    max_turns: int = 10,
    reasoning_effort: str = "low",
    max_tokens: int = 4096,
) -> dict:
    import concurrent.futures

    sys.path.insert(0, "/root")
    import molbio_core as mc
    remy = importlib.import_module("molbio_remy_v3")
    remy_v4 = importlib.import_module("molbio_remy_v4")
    remy_v5 = importlib.import_module("molbio_remy_v5")
    remy_v6 = importlib.import_module("molbio_remy_v6")

    t0 = time.time()
    os.chmod("/root", 0o700)
    if env_name in (remy_v4.ENV_NAME, remy_v5.ENV_NAME):
        version = remy_v4 if env_name == remy_v4.ENV_NAME else remy_v5
        task = version.build_task(mc._build_task("pcr_primer_design", difficulty, seed), seed)
        evaluate_design = partial(version.evaluate_design, base_verifier=mc._evaluate_molbio_design)
    elif env_name == remy.ENV_NAME:
        task = remy.build_task(env_name, difficulty, seed)
        evaluate_design = remy.evaluate_design
    elif env_name in remy_v6.REMY_V6_ENVS:
        task = remy_v6.build_task(env_name, difficulty, seed)
        evaluate_design = remy_v6.evaluate_design
    else:
        task = mc._build_task(env_name, difficulty, seed)
        evaluate_design = mc._evaluate_molbio_design
    task_id = task["task_id"]
    inspect_payload = {k: v for k, v in task.items() if k != "prompt"}
    if env_name == "codon_optimization_cloning":
        inspect_payload["ecoli_codon_weights"] = mc.ECOLI_CODON_WEIGHTS
        inspect_payload["restriction_sites"] = {k: mc.RESTRICTION_SITES[k] for k in task["forbidden_enzymes"]}
    prompt_v2 = task["prompt"].replace("use `inspect_target`", "read `task_data.json` via `run_python`").replace("Use `inspect_target` and `evaluate_design` (budget 6)", "Read `task_data.json` using `run_python`, validate with `evaluate_design` (budget 4)").replace("Use `inspect_target` (returns E. coli codon weights) and `evaluate_design` (budget 6)", "Read `task_data.json` via `run_python`, validate with `evaluate_design` (budget 4)").replace("inspect via `inspect_target`", "read `task_data.json` via `run_python`")

    def one_rollout(r_idx: int) -> dict:
        r_start = time.time()
        wdir = Path(tempfile.mkdtemp(prefix=f"mbv2_{task_id}_r{r_idx}_"))
        tmp_sub = wdir / ".tmp"
        tmp_sub.mkdir(exist_ok=True)
        tool_uid = 20000 + r_idx
        os.chown(wdir, tool_uid, tool_uid)
        os.chown(tmp_sub, tool_uid, tool_uid)
        wdir.chmod(0o700)
        (wdir / "task_data.json").write_text(json.dumps(inspect_payload, indent=2))

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_v2},
        ]
        halo_messages = list(messages)
        evals_used = 0
        py_calls = 0
        submitted_design = {}
        finish_reason = "max_turns"
        turns = 0
        prompt_tokens = completion_tokens = reasoning_tokens = 0
        api_cost = 0.0
        err_msg = None

        try:
            for turn in range(1, max_turns + 1):
                turns = turn
                if turn == max_turns and messages[-1].get("role") != "user":
                    nudge = {"role": "user", "content": "FINAL TURN: Call `submit_design` right now with your best design_json."}
                    messages.append(nudge)
                    halo_messages.append(nudge)
                body = _chat_completion(base_url, api_key, model, messages, TOOLS, temperature, max_tokens, reasoning_effort)
                u = body.get("usage", {}) or {}
                prompt_tokens += int(u.get("prompt_tokens") or 0)
                completion_tokens += int(u.get("completion_tokens") or 0)
                r_tok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("reasoning_tokens") or 0
                reasoning_tokens += int(r_tok)
                api_cost += float(u.get("cost") or 0.0)

                msg = body["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
                tcs = msg.get("tool_calls") or []

                api_asst = {"role": "assistant", "content": content}
                if msg.get("reasoning_details"):
                    api_asst["reasoning_details"] = msg["reasoning_details"]
                if tcs:
                    api_asst["tool_calls"] = tcs
                messages.append(api_asst)

                halo_asst = {"role": "assistant", "content": content}
                if reasoning_txt:
                    halo_asst["reasoning_content"] = reasoning_txt
                if tcs:
                    parsed = []
                    for tc in tcs:
                        fo = tc.get("function") or {}
                        ra = fo.get("arguments", "{}")
                        try:
                            ad = json.loads(ra) if isinstance(ra, str) else (ra or {})
                        except Exception:
                            ad = {"_raw": str(ra)}
                        parsed.append({"id": tc.get("id", f"c_{turn}"), "type": "function", "function": {"name": fo.get("name", ""), "arguments": ad}})
                    halo_asst["tool_calls"] = parsed
                halo_messages.append(halo_asst)

                if not tcs:
                    if turn == max_turns:
                        finish_reason = "no_submit"
                        break
                    if turn < max_turns - 1:
                        nudge = {"role": "user", "content": "Call `run_python`, `evaluate_design`, or `submit_design`."}
                        messages.append(nudge)
                        halo_messages.append(nudge)
                    continue

                submitted = False
                for tc in tcs:
                    tc_id = tc.get("id", f"c_{turn}")
                    fn = (tc.get("function") or {}).get("name", "")
                    ra = (tc.get("function") or {}).get("arguments", "{}")
                    try:
                        args = json.loads(ra) if isinstance(ra, str) else (ra or {})
                    except Exception:
                        args = {}
                    if fn == "run_python":
                        py_calls += 1
                        code = str(args.get("code", ""))
                        try:
                            proc = subprocess.Popen(
                                [sys.executable], cwd=str(wdir),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True,
                                user=tool_uid, group=tool_uid, extra_groups=[],
                                env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(wdir),
                                     "TMPDIR": str(tmp_sub), "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1"},
                            )
                            try:
                                stdout_s, stderr_s = proc.communicate(input=code, timeout=30)
                                out_txt = f"exit_code={proc.returncode}\n"
                                if stdout_s:
                                    out_txt += f"STDOUT:\n{stdout_s}\n"
                                if stderr_s:
                                    out_txt += f"STDERR:\n{stderr_s}\n"
                            except subprocess.TimeoutExpired:
                                try:
                                    os.killpg(proc.pid, signal.SIGKILL)
                                except ProcessLookupError:
                                    pass
                                proc.wait(timeout=5)
                                out_txt = "ERROR: Python script timed out after 30s."
                        except Exception as ex:
                            out_txt = f"ERROR: {type(ex).__name__}: {ex}"
                        if len(out_txt) > 5000:
                            out_txt = out_txt[:2500] + "\n...[truncated]...\n" + out_txt[-2000:]
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": out_txt}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                    elif fn == "evaluate_design":
                        if evals_used >= 4:
                            out_obj = {"error": "Evaluation budget (4/4) exhausted. Call submit_design."}
                        else:
                            evals_used += 1
                            dj = args.get("design_json", "{}")
                            try:
                                d_parsed = json.loads(dj) if isinstance(dj, str) else (dj or {})
                                out_obj = evaluate_design(task, d_parsed)
                                out_obj["evals_remaining"] = 4 - evals_used
                            except Exception as ex:
                                out_obj = {"all_pass": False, "failed_checks": [f"json_err({ex})"], "evals_remaining": 4 - evals_used}
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps(out_obj)}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                    elif fn == "submit_design":
                        dj = args.get("design_json", "{}")
                        try:
                            submitted_design = json.loads(dj) if isinstance(dj, str) else (dj or {})
                        except Exception:
                            submitted_design = {}
                        finish_reason = "submit_design"
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"status": "submitted"})}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                        submitted = True
                        break
                    else:
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"error": f"Unknown tool: {fn}"})}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                if submitted:
                    break
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            finish_reason = "error"

        shutil.rmtree(wdir, ignore_errors=True)
        ev = evaluate_design(task, submitted_design) if finish_reason == "submit_design" else {"all_pass": False, "failed_checks": [finish_reason], "metrics": {}}
        grade = 1 if ev["all_pass"] else 0
        if grade == 1:
            eff = max(0.0, 1.0 - (turns - 1) / max(1, max_turns))
            reward = round(0.70 + 0.30 * eff, 4)
        else:
            n_f = len(ev.get("failed_checks", []))
            reward = round((0.10 if finish_reason == "submit_design" else 0.0) + (0.15 if n_f == 1 else (0.08 if n_f == 2 else 0.0)), 4)

        return {
            "task_id": task_id, "env_suite": "molbio_design_v2", "rollout_idx": r_idx,
            "family": env_name, "difficulty": difficulty, "seed": seed,
            "provider": provider, "model": model, "grade": grade, "reward": reward,
            "failed_checks": ev.get("failed_checks", []), "metrics": ev.get("metrics", {}),
            "submitted_design": submitted_design, "finish_reason": finish_reason,
            "turns": turns, "py_calls": py_calls, "evals_used": evals_used,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "reasoning_tokens": reasoning_tokens,
            "api_cost": api_cost, "elapsed_sec": round(time.time() - r_start, 2), "error": err_msg,
            "messages": halo_messages, "tools": TOOLS,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, n_rollouts)) as ex:
        rollouts = list(ex.map(one_rollout, range(n_rollouts)))

    c_sec = round(time.time() - t0, 2)
    n_pass = sum(r["grade"] for r in rollouts)
    pr = n_pass / max(1, len(rollouts))
    return {
        "task_id": task_id, "env_suite": "molbio_design_v2", "family": env_name,
        "difficulty": difficulty, "seed": seed, "n_rollouts": len(rollouts),
        "n_pass": n_pass, "pass_rate": round(pr, 4),
        "in_grpo_band": (2 <= n_pass <= 6) if n_rollouts == 8 else (0.15 <= pr <= 0.85),
        "container_sec": c_sec, "est_modal_usd": round(c_sec * CPU_COST_PER_SEC, 5),
        "total_api_cost": round(sum(r["api_cost"] for r in rollouts), 5), "rollouts": rollouts,
    }


def _load_env() -> dict[str, str]:
    d = {}
    p = (Path(__file__).resolve().parents[3] / ".env" if (Path(__file__).resolve().parents[3] / ".env").exists() else Path.home() / ".env.bixbench")
    if p.exists():
        for l in p.read_text().splitlines():
            if "=" in l and not l.startswith("#"):
                k, v = l.split("=", 1)
                d[k.strip()] = v.strip()
    return d


@app.function(image=molbio_image, cpu=2.0, memory=4096, timeout=600)
def selftest_remy_generators() -> dict:
    sys.path.insert(0, "/root")
    molbio_core = importlib.import_module("molbio_core")
    molbio_remy_v3 = importlib.import_module("molbio_remy_v3")
    molbio_remy_v4 = importlib.import_module("molbio_remy_v4")
    molbio_remy_v5 = importlib.import_module("molbio_remy_v5")
    molbio_remy_v6 = importlib.import_module("molbio_remy_v6")

    global _chat_completion

    checks = molbio_remy_v3.selftest()
    checks["v4"] = molbio_remy_v4.selftest(molbio_core._build_task, molbio_core._evaluate_molbio_design)
    checks["v5"] = molbio_remy_v5.selftest(molbio_core._build_task, molbio_core._evaluate_molbio_design)
    checks["v6"] = molbio_remy_v6.selftest()
    task = molbio_remy_v3.build_task(molbio_remy_v3.ENV_NAME, difficulty=2, seed=27500)
    design = molbio_remy_v3.solve_reference(task)
    sentinel = Path("/root/remy_sandbox_sentinel")
    if sentinel.exists():
        raise RuntimeError("Selftest sentinel already exists")
    sentinel.write_text("nonsecret sandbox selftest sentinel")
    sentinel.chmod(0o600)
    first_code = (
        "import os\n"
        "from pathlib import Path\n"
        "assert os.geteuid() >= 20000\n"
        "assert not any(name in os.environ for name in "
        "('OPENROUTER_API_KEY', 'NEBIUS_API_KEY', 'MODAL_VLLM_API_KEY'))\n"
        "try:\n"
        "    Path('/root/remy_sandbox_sentinel').read_text()\n"
        "except PermissionError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Root sentinel was readable')\n"
        "Path('_run.py').unlink(missing_ok=True)\n"
        "Path('_run.py').symlink_to('/root/remy_sandbox_sentinel')\n"
        "print('isolation and symlink checks passed')\n"
    )

    def fake_chat(*args):
        messages = args[3]
        round_index = sum(message.get("role") == "assistant" for message in messages)
        calls = [
            ("run_python", {"code": first_code}),
            ("run_python", {"code": "print('second call works')"}),
            ("submit_design", {"design_json": json.dumps(design)}),
        ]
        name, arguments = calls[round_index]
        return {"choices": [{"message": {"content": "", "tool_calls": [{
            "id": f"selftest_{round_index}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}}]}

    original_chat = _chat_completion
    original_key = os.environ.get("OPENROUTER_API_KEY")
    try:
        _chat_completion = fake_chat
        os.environ["OPENROUTER_API_KEY"] = "selftest"
        result = run_molbio_v2_task.local(
            env_name=molbio_remy_v3.ENV_NAME, difficulty=2, seed=27500,
            n_rollouts=1, provider="selftest", base_url="selftest", api_key="selftest",
            model="selftest", max_turns=4,
        )
        assert result["n_pass"] == 1
        rollout = result["rollouts"][0]
        assert rollout["grade"] == 1 and rollout["error"] is None and rollout["py_calls"] == 2
        responses = [message["content"] for message in rollout["messages"] if message.get("role") == "tool"]
        assert len(responses) == 3
        assert all(response.startswith("exit_code=0\n") for response in responses[:2])
        assert "isolation and symlink checks passed" in responses[0]
        assert "second call works" in responses[1]
        assert sentinel.read_text() == "nonsecret sandbox selftest sentinel"
        for fixture_name, fixture_module, fixture_seed in (
            ("v4", molbio_remy_v4, 27501), ("v5", molbio_remy_v5, 27502),
        ):
            contract_task = fixture_module.build_task(molbio_core._build_task("pcr_primer_design", 2, fixture_seed), fixture_seed)
            contract_design = fixture_module.solve_reference(contract_task)

            def fake_contract_chat(*args, expected_design=contract_design):
                messages = args[3]
                assert "inspect_target" not in messages[1]["content"]
                assert "four calls" in messages[1]["content"]
                round_index = sum(message.get("role") == "assistant" for message in messages)
                if round_index == 0:
                    calls = [("run_python", {"code": first_code})]
                elif round_index == 1:
                    calls = [("evaluate_design", {"design_json": json.dumps(expected_design)})] * 5
                else:
                    calls = [("submit_design", {"design_json": json.dumps(expected_design)})]
                return {"choices": [{"message": {"content": "", "tool_calls": [
                    {"id": f"contract_selftest_{round_index}_{index}", "type": "function",
                     "function": {"name": name, "arguments": json.dumps(arguments)}}
                    for index, (name, arguments) in enumerate(calls)
                ]}}]}

            _chat_completion = fake_contract_chat
            contract_result = run_molbio_v2_task.local(
                env_name=fixture_module.ENV_NAME, difficulty=2, seed=fixture_seed,
                n_rollouts=1, provider="selftest", base_url="selftest", api_key="selftest",
                model="selftest", max_turns=4,
            )
            assert contract_result["n_pass"] == 1
            contract_rollout = contract_result["rollouts"][0]
            assert contract_rollout["error"] is None and contract_rollout["evals_used"] == 4
            contract_responses = [message["content"] for message in contract_rollout["messages"] if message.get("role") == "tool"]
            assert len(contract_responses) == 7 and contract_responses[0].startswith("exit_code=0\n")
            assert all(json.loads(value)["all_pass"] for value in contract_responses[1:5])
            assert [json.loads(value)["evals_remaining"] for value in contract_responses[1:5]] == [3, 2, 1, 0]
            assert "Evaluation budget (4/4) exhausted" in json.loads(contract_responses[5])["error"]
            assert sentinel.read_text() == "nonsecret sandbox selftest sentinel"
            checks[fixture_name]["tool_contract_checks_passed"] = True
    finally:
        _chat_completion = original_chat
        if original_key is None:
            os.environ.pop("OPENROUTER_API_KEY", None)
        else:
            os.environ["OPENROUTER_API_KEY"] = original_key
        sentinel.unlink()
    checks["tool_process_checks_passed"] = True
    return checks


@app.local_entrypoint()
def main(
    mode: str = "run",
    provider: str = "openrouter",
    model: str = "google/gemma-4-26b-a4b-it",
    envs: str = "pcr_primer_design,codon_optimization_cloning,amp_peptide_design,crispr_grna_hdr_design",
    difficulties: str = "2,3",
    seeds_per_cell: int = 1,
    seed_offset: int = 2500,
    n_rollouts: int = 8,
    temperature: float = 0.7,
    max_turns: int = 10,
    reasoning_effort: str = "low",
    max_tokens: int = 4096,
    concurrency: int = 6,
    tag: str = "molbio_v2_calib",
):
    if mode == "selftest":
        result = selftest_remy_generators.remote()
        json.dump(result, sys.stdout)
        sys.stdout.write("\n")
        sys.stdout.flush()
        return
    if mode != "run":
        raise ValueError(f"Unknown mode: {mode}")
    out_dir = Path(f"{BASE}/molbio/runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _load_env()
    if provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"
        api_key = env["OPENROUTER_API_KEY"]
    elif provider == "nebius":
        base_url = "https://api.tokenfactory.nebius.com/v1"
        api_key = env["NEBIUS_API_KEY"]
    elif provider.startswith("http://") or provider.startswith("https://"):
        base_url = provider.rstrip("/")
        api_key = os.environ.get("MODAL_VLLM_API_KEY") or env["MODAL_VLLM_API_KEY"]
        if not api_key:
            raise ValueError("MODAL_VLLM_API_KEY must be nonempty")
    else:
        raise ValueError(provider)

    env_list = [e.strip() for e in envs.split(",") if e.strip()]
    diff_list = [int(x.strip()) for x in difficulties.split(",") if x.strip()]
    specs = []
    for ei, e in enumerate(env_list):
        for d in diff_list:
            for s in range(seeds_per_cell):
                specs.append((e, d, seed_offset + ei * 1000 + d * 100 + s))

    summary_path = out_dir / f"molbio_{tag}_summary.jsonl"
    traces_path = out_dir / f"molbio_{tag}_trajectories.jsonl"
    sft_path = out_dir / f"molbio_{tag}_winning_sft.jsonl"

    print(f"Running MolBio-Design v2 [{tag}]: {len(specs)} tasks x {n_rollouts} = {len(specs)*n_rollouts} rollouts | {provider} {model}", flush=True)
    tot_modal = tot_api = 0.0
    tot_pass = tot_roll = in_band = win_sft = 0

    for i in range(0, len(specs), concurrency):
        wave = specs[i : i + concurrency]
        handles = [
            (
                sp,
                run_molbio_v2_task.spawn(
                    env_name=sp[0], difficulty=sp[1], seed=sp[2],
                    n_rollouts=n_rollouts, provider=provider, base_url=base_url, api_key=api_key,
                    model=model, temperature=temperature, max_turns=max_turns,
                    reasoning_effort=reasoning_effort, max_tokens=max_tokens,
                ),
            )
            for sp in wave
        ]
        for sp, h in handles:
            try:
                res = h.get()
            except Exception as e:
                print(f"  [ERR {sp}]: {e}", flush=True)
                continue
            tot_modal += res["est_modal_usd"]
            tot_api += res["total_api_cost"]
            tot_pass += res["n_pass"]
            tot_roll += res["n_rollouts"]
            if res["in_grpo_band"]:
                in_band += 1
            with open(summary_path, "a") as fs:
                fs.write(json.dumps({k: v for k, v in res.items() if k != "rollouts"}) + "\n")
            with open(traces_path, "a") as ft, open(sft_path, "a") as fw:
                for r in res["rollouts"]:
                    ft.write(json.dumps(r) + "\n")
                    if r["grade"] == 1 and r["finish_reason"] == "submit_design":
                        fw.write(json.dumps({
                            "task_id": r["task_id"], "env_suite": "molbio_design_v2",
                            "family": r["family"], "difficulty": r["difficulty"],
                            "model": r["model"], "provider": r["provider"],
                            "reward": r["reward"], "turns": r["turns"],
                            "prompt": r["messages"], "tools": r["tools"],
                        }) + "\n")
                        win_sft += 1
            bt = "SWEET_SPOT" if res["in_grpo_band"] else ("TOO_HARD" if res["n_pass"] <= 1 else "TOO_EASY")
            print(
                f"  [{res['task_id']:24s}] pass={res['n_pass']}/{res['n_rollouts']} ({100*res['pass_rate']:5.1f}%) "
                f"[{bt:10s}] t={res['container_sec']:5.1f}s modal=${res['est_modal_usd']:.4f} api=${res['total_api_cost']:.4f}",
                flush=True,
            )

    print(
        f"\n=== DONE MolBio v2 [{tag}]: tasks={len(specs)} | in_4of8_band={in_band}/{len(specs)} | "
        f"rollouts={tot_pass}/{tot_roll} ({100*tot_pass/max(1,tot_roll):.1f}%) | "
        f"winning_sft={win_sft} | Modal=${tot_modal:.4f} | API=${tot_api:.4f} ===",
        flush=True,
    )
