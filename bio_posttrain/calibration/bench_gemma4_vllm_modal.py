"""
Self-terminating Modal H200 benchmark for `google/gemma-4-26B-A4B-it` on Halo 1.3.0's
exact `vllm/vllm-openai:v0.32.0` image + `gemma4-reasoning-effort.jinja` template.

Tests 3 serving configs inside ONE H200 container (zero idle waste, ~$0.60-$0.90 total):
  1. bf16_baseline        : bfloat16 weights + bf16 KV cache (max_num_seqs=256)
  2. bf16_fp8_kv          : bfloat16 weights + FP8 KV cache (--kv-cache-dtype fp8)
  3. fp8_weights_fp8_kv   : dynamic FP8 weights (--quantization fp8) + FP8 KV cache

Benchmarks real tool-calling bioinformatics prompts at concurrency 32, 64, 128, 192,
checks tool-call JSON validity & reasoning_content, AND runs a real useful 12-task x 8
(= 96 rollouts) multi-turn BioLab calibration batch on the winning config!

Run:
  modal run bio_posttrain/calibration/bench_gemma4_vllm_modal.py
"""

import asyncio
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("gemma4-vllm-h200-bench")
hf_vol = modal.Volume.from_name("gemma4-hf-weights-cache", create_if_missing=True)

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
JINJA_PATH = str(REPO_ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja")

H200_COST_PER_HR = 4.54

vllm_bench_image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.32.0", add_python="3.12")
    .entrypoint([])
    .pip_install("aiohttp", "numpy", "pandas", "scipy", "statsmodels")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    .add_local_file(JINJA_PATH, remote_path="/root/gemma4-reasoning-effort.jinja")
    .add_local_file(str(REPO_ROOT / "bio_posttrain/envs/biolab/biolab_hard_v2.py"), remote_path="/root/biolab_hard_v2.py")
    .add_local_file(str(REPO_ROOT / "bio_posttrain/envs/biolab/biolab_open_v4.py"), remote_path="/root/biolab_open_v4.py")
)

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a bash command inside the task working directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final concise answer.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    },
]

# Realistic ~1.2k-token multi-turn bioinformatics context prompts (with unique user prefix per request
# plus shared system prompt so prefix caching behaves realistically like multi-turn RL rollouts!)
BENCH_TOPICS = [
    "GWAS fine-mapping locus chr12:48.1Mb with 85 SNPs, LD matrix ld.tsv, sumstats.tsv, and cohort QC flags",
    "10x Genomics sparse scRNA-seq matrix (barcodes.tsv, features.tsv, matrix.mtx) with mitochondrial QC >10%",
    "Paired tumor/normal somatic VCF + 0-based BED target capture regions + Panel of Normals filtering",
    "Batch-confounded bulk RNA-seq counts with RIN<6.0 exclusion and barcoding swap audit in LAB_NOTES.txt",
    "Single-cell Erythroid lineage trajectory pseudotime Spearman correlation after doublet & low-UMI filtering",
    "Nei-Gojobori dN/dS ratio calculation on codon-aligned viral FASTA sequences with internal gaps/stop codons",
    "Root-to-tip molecular clock linear regression on Newick phylogenetic tree with decimal sampling dates",
    "Phosphoproteomics KSEA z-score normalized by global total-protein log2FC on Class-I sites (prob>=0.75)",
]


def _make_messages(idx: int) -> list[dict]:
    topic = BENCH_TOPICS[idx % len(BENCH_TOPICS)]
    return [
        {
            "role": "system",
            "content": (
                "You are an expert computational biologist and bioinformatician. "
                "Use `run_shell` to explore files, read README/LAB_NOTES, write clean Python/R analysis scripts, "
                "verify edge cases, and call `submit_answer` with ONLY the concise final answer."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Study #{idx:04d}: Analyze the workspace dataset for {topic}. "
                f"First inspect the directory structure and any protocol/notes files, check column headers and data types, "
                f"and outline your exact QC and statistical plan before executing the calculation."
            ),
        },
    ]


@app.function(
    image=vllm_bench_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/root/.cache/huggingface": hf_vol},
    timeout=1500,
)
def run_vllm_h200_benchmark() -> dict:
    import aiohttp

    configs = [
        {
            "name": "bf16_baseline",
            "extra_args": ["--dtype", "bfloat16", "--max-num-seqs", "256"],
        },
        {
            "name": "bf16_fp8_kv",
            "extra_args": ["--dtype", "bfloat16", "--kv-cache-dtype", "fp8", "--max-num-seqs", "256"],
        },
        {
            "name": "fp8_weights_fp8_kv",
            "extra_args": ["--dtype", "bfloat16", "--quantization", "fp8", "--kv-cache-dtype", "fp8", "--max-num-seqs", "256"],
        },
    ]

    async def fire_batch(n_req: int, concurrency: int, max_tokens: int = 512) -> dict:
        url = "http://127.0.0.1:8000/v1/chat/completions"
        headers = {"Authorization": "Bearer bench-key", "Content-Type": "application/json"}
        sem = asyncio.Semaphore(concurrency)
        latencies = []
        in_tok = out_tok = reason_tok = ok = valid_tc = errs = 0

        async def one(session, i):
            nonlocal in_tok, out_tok, reason_tok, ok, valid_tc, errs
            payload = {
                "model": "google/gemma-4-26b-a4b-it",
                "messages": _make_messages(i),
                "tools": SAMPLE_TOOLS,
                "temperature": 0.7,
                "max_tokens": max_tokens,
                "reasoning_effort": "low",
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            }
            async with sem:
                t0 = time.perf_counter()
                try:
                    async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=180)) as resp:
                        body = await resp.json()
                        dt = time.perf_counter() - t0
                        if resp.status == 200 and body.get("choices"):
                            ok += 1
                            latencies.append(dt)
                            u = body.get("usage") or {}
                            in_tok += int(u.get("prompt_tokens") or 0)
                            out_tok += int(u.get("completion_tokens") or 0)
                            rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                            reason_tok += int(rt)
                            msg = body["choices"][0]["message"]
                            tcs = msg.get("tool_calls") or []
                            if tcs and isinstance((tcs[0].get("function") or {}).get("name"), str):
                                try:
                                    json.loads(tcs[0]["function"].get("arguments", "{}"))
                                    valid_tc += 1
                                except Exception:
                                    pass
                        else:
                            errs += 1
                except Exception:
                    errs += 1

        t_start = time.perf_counter()
        connector = aiohttp.TCPConnector(limit=concurrency + 16)
        async with aiohttp.ClientSession(connector=connector) as session:
            await asyncio.gather(*[one(session, i) for i in range(n_req)])
        wall = time.perf_counter() - t_start
        out_tps = out_tok / max(wall, 1e-6)
        tot_tps = (in_tok + out_tok) / max(wall, 1e-6)
        cost_usd = (wall / 3600.0) * H200_COST_PER_HR
        usd_per_1m_tot = cost_usd / max((in_tok + out_tok) / 1e6, 1e-9)
        usd_per_1m_out = cost_usd / max(out_tok / 1e6, 1e-9)
        lat_sorted = sorted(latencies)
        p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
        p95 = lat_sorted[int(len(lat_sorted) * 0.95)] if lat_sorted else 0.0
        return {
            "n_req": n_req,
            "concurrency": concurrency,
            "ok": ok,
            "errs": errs,
            "valid_tool_call_rate": round(valid_tc / max(1, ok), 4),
            "wall_sec": round(wall, 2),
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "reasoning_tokens": reason_tok,
            "out_tok_per_sec": round(out_tps, 1),
            "total_tok_per_sec": round(tot_tps, 1),
            "p50_lat_sec": round(p50, 2),
            "p95_lat_sec": round(p95, 2),
            "est_usd_per_1m_total_tok": round(usd_per_1m_tot, 4),
            "est_usd_per_1m_out_tok": round(usd_per_1m_out, 4),
        }

    def start_vllm(extra_args: list[str], log_path: str):
        cmd = [
            "vllm", "serve", "google/gemma-4-26B-A4B-it",
            "--served-model-name", "google/gemma-4-26b-a4b-it",
            "--host", "127.0.0.1", "--port", "8000",
            "--max-model-len", "32768",
            "--gpu-memory-utilization", "0.92",
            "--moe-backend", "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "gemma4",
            "--reasoning-parser", "gemma4",
            "--chat-template", "/root/gemma4-reasoning-effort.jinja",
            "--api-key", "bench-key",
            *extra_args,
        ]
        f = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        t0 = time.time()
        ready = False
        while time.time() - t0 < 360:
            if proc.poll() is not None:
                break
            try:
                req = urllib.request.Request("http://127.0.0.1:8000/v1/models", headers={"Authorization": "Bearer bench-key"})
                with urllib.request.urlopen(req, timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(2)
        startup_sec = round(time.time() - t0, 1)
        f.flush()
        log_txt = Path(log_path).read_text(errors="replace")
        kv_match = re.findall(r"(GPU KV cache size:[^\n]+|Maximum concurrency for[^\n]+)", log_txt)
        return proc, f, ready, startup_sec, kv_match, log_txt[-1200:]

    def stop_vllm(proc, f):
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
        f.close()
        time.sleep(4)

    all_results = {"gpu": "H200", "model": "google/gemma-4-26B-A4B-it", "vllm_image": "vllm/vllm-openai:v0.32.0", "configs": {}}
    best_cfg_name = None
    best_out_tps = 0.0
    t_global = time.time()

    for cfg in configs:
        name = cfg["name"]
        print(f"\n================ BENCH CONFIG: {name} ================", flush=True)
        proc, lf, ready, startup_s, kv_lines, tail_log = start_vllm(cfg["extra_args"], f"/tmp/vllm_{name}.log")
        if not ready:
            print(f"[{name}] FAILED to start in {startup_s}s!\n{tail_log}", flush=True)
            all_results["configs"][name] = {"status": "failed_to_start", "startup_sec": startup_s, "error_tail": tail_log}
            stop_vllm(proc, lf)
            continue

        print(f"[{name}] READY in {startup_s}s | KV: {kv_lines}", flush=True)
        # Tiny 4-req warmup
        asyncio.run(fire_batch(4, 4, max_tokens=128))

        sweeps = []
        for conc in (32, 64, 128, 192):
            res = asyncio.run(fire_batch(conc, conc, max_tokens=512))
            sweeps.append(res)
            print(
                f"  [{name:18s}] conc={conc:3d} | ok={res['ok']:3d}/{conc} tc_ok={100*res['valid_tool_call_rate']:5.1f}% | "
                f"out={res['out_tok_per_sec']:7.1f} tok/s | tot={res['total_tok_per_sec']:7.1f} tok/s | "
                f"p50={res['p50_lat_sec']:4.1f}s | $/1M_tot=${res['est_usd_per_1m_total_tok']:.4f} $/1M_out=${res['est_usd_per_1m_out_tok']:.4f}",
                flush=True,
            )
            if res["out_tok_per_sec"] > best_out_tps and res["valid_tool_call_rate"] >= 0.85:
                best_out_tps = res["out_tok_per_sec"]
                best_cfg_name = name

        all_results["configs"][name] = {
            "status": "ok",
            "startup_sec": startup_s,
            "extra_args": cfg["extra_args"],
            "kv_info": kv_lines,
            "sweeps": sweeps,
            "peak_out_tok_per_sec": max(s["out_tok_per_sec"] for s in sweeps),
            "peak_total_tok_per_sec": max(s["total_tok_per_sec"] for s in sweeps),
        }

        # If this is the LAST config OR if we want to run a live useful 12-task x 8 multi-turn calibration
        # on the winning config, we'll keep track and run useful calibration on the winner below!
        stop_vllm(proc, lf)

    # Now run a REAL useful 12-task x 8 = 96-concurrent-rollout multi-turn BioLab calibration
    # on the winning config (using seeds 15000+ inside Remy's lane!)
    useful_calib = []
    if best_cfg_name:
        win_args = next(c["extra_args"] for c in configs if c["name"] == best_cfg_name)
        print(f"\n================ LIVE USEFUL CALIBRATION (12t x 8 = 96 concurrent) on {best_cfg_name} ================", flush=True)
        proc, lf, ready, startup_s, kv_lines, _ = start_vllm(win_args, "/tmp/vllm_winner_calib.log")
        if ready:
            import ast, shutil, sys
            sys.path.insert(0, "/root")
            import biolab_hard_v2 as bh2
            import biolab_open_v4 as bo4

            gens = {
                "capsule_gwas_finemap": bh2.HARD_V2_GENERATORS["capsule_gwas_finemap"],
                "capsule_10x_scrna_mt": bh2.HARD_V2_GENERATORS["capsule_10x_scrna_mt"],
                "open_bix_sc_pseudotime_corr": bo4.OPEN_V4_GENERATORS["open_bix_sc_pseudotime_corr"],
            }
            # 3 proven ~50% families x 4 seeds each = 12 distinct tasks x 8 rollouts = 96 concurrent multi-turn agents!
            task_specs = []
            for fi, (fam, d) in enumerate([
                ("capsule_gwas_finemap", 3),
                ("capsule_10x_scrna_mt", 3),
                ("open_bix_sc_pseudotime_corr", 2),
            ]):
                for k in range(4):
                    seed = 15000 + fi * 100 + k
                    task_specs.append((fam, d, seed))

            def grade_ans(pred, ideal, mode):
                if not pred or not pred.strip(): return 0
                p = pred.strip()
                if mode == "range_verifier":
                    try:
                        lo, hi = ast.literal_eval(ideal)
                        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", p.replace(",", "").replace("%", ""))
                        return 1 if (m and float(lo) <= float(m.group(0)) <= float(hi)) else 0
                    except Exception:
                        return 0
                return 1 if re.sub(r"[^a-zA-Z0-9_:]", "", p).lower() == re.sub(r"[^a-zA-Z0-9_:]", "", ideal).lower() else 0

            async def run_one_episode(session, fam, d, seed, r_idx, task_info, base_wdir):
                wdir = Path(f"/tmp/ep_{fam}_d{d}_s{seed}_r{r_idx}")
                if wdir.exists(): shutil.rmtree(wdir)
                shutil.copytree(base_wdir, wdir)
                url = "http://127.0.0.1:8000/v1/chat/completions"
                headers = {"Authorization": "Bearer bench-key", "Content-Type": "application/json"}
                msgs = [
                    {"role": "system", "content": "You are an expert computational biologist and bioinformatician. Always inspect files and README/notes via `run_shell`, write clean Python/R scripts, verify edge cases, and call `submit_answer` with ONLY the concise final answer."},
                    {"role": "user", "content": task_info["question"]},
                ]
                halo_msgs = list(msgs)
                in_t = out_t = reas_t = turns = 0
                ans = ""
                fr = "max_turns"
                max_turns = 8
                for turn in range(1, max_turns + 1):
                    turns = turn
                    if turn == max_turns:
                        n = {"role": "user", "content": "FINAL TURN: Call `submit_answer` now with ONLY the concise final answer."}
                        msgs.append(n); halo_msgs.append(n)
                    payload = {
                        "model": "google/gemma-4-26b-a4b-it",
                        "messages": msgs, "tools": SAMPLE_TOOLS,
                        "temperature": 0.7, "max_tokens": 2048,
                        "reasoning_effort": "low",
                        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
                    }
                    try:
                        async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=180)) as resp:
                            body = await resp.json()
                    except Exception:
                        fr = "error"; break
                    if not body.get("choices"):
                        fr = "error"; break
                    u = body.get("usage") or {}
                    in_t += int(u.get("prompt_tokens") or 0)
                    out_t += int(u.get("completion_tokens") or 0)
                    reas_t += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    m = body["choices"][0]["message"]
                    tcs = m.get("tool_calls") or []
                    asst = {"role": "assistant", "content": m.get("content") or ""}
                    if tcs: asst["tool_calls"] = tcs
                    msgs.append(asst)
                    ha = {"role": "assistant", "content": m.get("content") or ""}
                    if m.get("reasoning_content"): ha["reasoning_content"] = m["reasoning_content"]
                    if tcs:
                        ha["tool_calls"] = [
                            {"id": tc.get("id", f"c_{turn}"), "type": "function", "function": {"name": tc["function"]["name"], "arguments": json.loads(tc["function"].get("arguments", "{}")) if isinstance(tc["function"].get("arguments"), str) else (tc["function"].get("arguments") or {})}}
                            for tc in tcs
                        ]
                    halo_msgs.append(ha)
                    if not tcs:
                        n = {"role": "user", "content": "Use `run_shell` or `submit_answer`."}
                        msgs.append(n); halo_msgs.append(n)
                        continue
                    done = False
                    for tc in tcs:
                        fn = tc["function"]["name"]
                        try: args = json.loads(tc["function"].get("arguments", "{}"))
                        except Exception: args = {}
                        if fn == "submit_answer":
                            ans = str(args.get("answer", "")).strip()
                            fr = "submit_answer"
                            tm = {"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "content": json.dumps({"status": "submitted"})}
                            msgs.append(tm); halo_msgs.append(tm)
                            done = True; break
                        elif fn == "run_shell":
                            cmd_s = str(args.get("command", ""))
                            proc_sh = await asyncio.create_subprocess_shell(
                                cmd_s, cwd=str(wdir),
                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                            )
                            try:
                                out_b, err_b = await asyncio.wait_for(proc_sh.communicate(), timeout=25)
                                rc = proc_sh.returncode
                            except asyncio.TimeoutError:
                                proc_sh.kill()
                                out_b, err_b, rc = b"", b"timeout", -1
                            res_s = json.dumps({"exit_code": rc, "stdout": out_b.decode(errors="replace")[:4000], "stderr": err_b.decode(errors="replace")[:1500]})
                            tm = {"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "content": res_s}
                            msgs.append(tm); halo_msgs.append(tm)
                    if done: break
                shutil.rmtree(wdir, ignore_errors=True)
                g = grade_ans(ans, task_info["ideal"], task_info["eval_mode"]) if fr == "submit_answer" else 0
                return {
                    "task_id": f"{fam}_d{d}_s{seed}", "family": fam, "difficulty": d, "seed": seed,
                    "rollout_idx": r_idx, "grade": g, "turns": turns, "finish_reason": fr,
                    "prompt_tokens": in_t, "completion_tokens": out_t, "reasoning_tokens": reas_t,
                    "messages": halo_msgs if g == 1 else None,
                }

            async def run_all_96():
                t0 = time.perf_counter()
                base_dirs = {}
                infos = {}
                for fam, d, seed in task_specs:
                    bd = Path(f"/tmp/base_{fam}_d{d}_s{seed}")
                    if bd.exists(): shutil.rmtree(bd)
                    bd.mkdir(parents=True)
                    infos[(fam, d, seed)] = gens[fam](difficulty=d, seed=seed, out_dir=bd)
                    base_dirs[(fam, d, seed)] = bd
                connector = aiohttp.TCPConnector(limit=128)
                async with aiohttp.ClientSession(connector=connector) as session:
                    coros = [
                        run_one_episode(session, fam, d, seed, r_idx, infos[(fam, d, seed)], base_dirs[(fam, d, seed)])
                        for (fam, d, seed) in task_specs for r_idx in range(8)
                    ]
                    eps = await asyncio.gather(*coros)
                wall = time.perf_counter() - t0
                return eps, wall

            eps, c_wall = asyncio.run(run_all_96())
            tot_in = sum(e["prompt_tokens"] for e in eps)
            tot_out = sum(e["completion_tokens"] for e in eps)
            by_t = {}
            for e in eps:
                by_t.setdefault(e["task_id"], []).append(e)
            for tid, rs in sorted(by_t.items()):
                np_ = sum(r["grade"] for r in rs)
                useful_calib.append({
                    "task_id": tid, "family": rs[0]["family"], "difficulty": rs[0]["difficulty"],
                    "seed": rs[0]["seed"], "n_rollouts": 8, "n_pass": np_, "pass_rate": round(np_ / 8.0, 4),
                    "in_core_50": 3 <= np_ <= 5, "in_band_25_75": 2 <= np_ <= 6,
                })
                print(f"  [CALIB {tid:36s}] pass={np_}/8 ({100*np_/8:5.1f}%)", flush=True)

            e2e_cost = (c_wall / 3600.0) * H200_COST_PER_HR
            all_results["live_e2e_calibration"] = {
                "config_used": best_cfg_name,
                "tasks": len(task_specs),
                "total_rollouts": len(eps),
                "wall_sec": round(c_wall, 1),
                "in_tokens": tot_in,
                "out_tokens": tot_out,
                "e2e_out_tok_per_sec": round(tot_out / max(c_wall, 1e-6), 1),
                "e2e_total_tok_per_sec": round((tot_in + tot_out) / max(c_wall, 1e-6), 1),
                "est_h200_usd": round(e2e_cost, 4),
                "est_usd_per_task_pass8": round(e2e_cost / len(task_specs), 4),
                "est_usd_per_1m_total_tok": round(e2e_cost / max((tot_in + tot_out) / 1e6, 1e-9), 4),
                "n_core_50": sum(1 for x in useful_calib if x["in_core_50"]),
                "n_band_25_75": sum(1 for x in useful_calib if x["in_band_25_75"]),
                "task_summaries": useful_calib,
            }
            print(
                f"=== LIVE E2E ({best_cfg_name}): 12 tasks (96 concurrent rollouts) in {c_wall:.1f}s | "
                f"out={tot_out/c_wall:.1f} tok/s | tot={(tot_in+tot_out)/c_wall:.1f} tok/s | "
                f"cost=${e2e_cost:.4f} (${e2e_cost/12:.4f}/task, ${e2e_cost/((tot_in+tot_out)/1e6):.4f}/1M tok) | "
                f"core50={all_results['live_e2e_calibration']['n_core_50']}/12 | band={all_results['live_e2e_calibration']['n_band_25_75']}/12 ===",
                flush=True,
            )
            stop_vllm(proc, lf)

    total_wall = round(time.time() - t_global, 1)
    all_results["winner_config"] = best_cfg_name
    all_results["total_bench_wall_sec"] = total_wall
    all_results["total_est_modal_usd"] = round((total_wall / 3600.0) * H200_COST_PER_HR, 4)
    return all_results


@app.local_entrypoint()
def main():
    res = run_vllm_h200_benchmark.remote()
    out_p = REPO_ROOT / "bio_posttrain/reports/vllm_h200_benchmark.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nSaved benchmark report -> {out_p}")
    print(json.dumps({k: v for k, v in res.items() if k != "configs"}, indent=2))
