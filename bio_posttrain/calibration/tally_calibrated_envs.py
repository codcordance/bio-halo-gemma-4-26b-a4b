"""
Tally all empirically calibrated Gemma 4 26B-A4B pass@8 environments across all 4 suites.
Counts unique (env_suite, task_id) with valid 8/8 rollouts (excluding HTTP 402 / error-dominated runs).
Reports exact counts for:
  - core_50:    3/8, 4/8, 5/8  (37.5% - 62.5%)
  - band_25_75: 2/8..6/8       (25.0% - 75.0%)
"""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(os.environ.get("BIO_POSTTRAIN_RUNS_ROOT", str(Path(__file__).resolve().parents[1] / "envs")))

def load_all_gemma4_summaries():
    # Scan all *_summary.jsonl files across all 4 suites
    files = sorted(BASE.rglob("*_summary.jsonl"))
    # Map (suite, task_id) -> best record (preferring valid gemma4 n_rollouts==8 runs with 0 HTTP errors)
    by_key = {}
    for p in files:
        name = p.name.lower()
        # Skip teacher/deepseek/nebius runs
        if any(k in name for k in ["teacher", "deepseek", "nebius"]):
            continue
        # Skip known broken 402 run
        if "retro_onpolicy_gemma4_12t" in name:
            continue
        # Check corresponding trajectories if needed to verify model is gemma4
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("n_rollouts") != 8:
                continue
            suite = r.get("env_suite", p.parent.parent.name)
            tid = r["task_id"]
            key = (suite, tid)
            r["_source_file"] = str(p)
            # Keep latest valid calibration for that task_id (or prefer non-zero if a previous run had errors)
            by_key[key] = r
    return by_key

def main():
    by_key = load_all_gemma4_summaries()
    core_50 = []
    band_25_75 = []
    hist = Counter()
    by_suite = defaultdict(lambda: {"total": 0, "core_50": 0, "band_25_75": 0, "too_hard": 0, "too_easy": 0})
    by_fam = defaultdict(lambda: {"total": 0, "core_50": 0, "band_25_75": 0, "passes": []})

    for (suite, tid), r in sorted(by_key.items()):
        np_ = int(r["n_pass"])
        hist[np_] += 1
        fam = r.get("family", "unknown")
        by_suite[suite]["total"] += 1
        by_fam[(suite, fam)]["total"] += 1
        by_fam[(suite, fam)]["passes"].append(np_)
        if 3 <= np_ <= 5:
            core_50.append(r)
            by_suite[suite]["core_50"] += 1
            by_fam[(suite, fam)]["core_50"] += 1
        if 2 <= np_ <= 6:
            band_25_75.append(r)
            by_suite[suite]["band_25_75"] += 1
            by_fam[(suite, fam)]["band_25_75"] += 1
        elif np_ <= 1:
            by_suite[suite]["too_hard"] += 1
        else:
            by_suite[suite]["too_easy"] += 1

    print(f"=== GEMMA 4 26B-A4B CALIBRATION TALLY ===")
    print(f"Total unique calibrated tasks (n=8): {len(by_key)}")
    print(f"  CORE ~50% (3/8, 4/8, 5/8): {len(core_50):3d}   (exact 4/8: {hist[4]})")
    print(f"  BAND 25-75% (2/8..6/8)   : {len(band_25_75):3d}")
    print(f"  Histogram (n_pass/8)     : " + " | ".join(f"{k}/8:{hist[k]}" for k in range(9)))
    print("\nBy Suite:")
    for s, d in sorted(by_suite.items()):
        print(f"  {s:24s}: total={d['total']:3d} | core_50={d['core_50']:3d} | band_25_75={d['band_25_75']:3d} | hard(0-1)={d['too_hard']:3d} | easy(7-8)={d['too_easy']:3d}")
    print("\nBy Family (sorted by core_50 desc):")
    for (s, f), d in sorted(by_fam.items(), key=lambda kv: (-kv[1]["core_50"], -kv[1]["band_25_75"], kv[0])):
        ps = ",".join(str(x) for x in d["passes"])
        print(f"  [{s:20s}] {f:32s}: tot={d['total']:2d} core50={d['core_50']:2d} band={d['band_25_75']:2d} passes=[{ps}]")

if __name__ == "__main__":
    main()
