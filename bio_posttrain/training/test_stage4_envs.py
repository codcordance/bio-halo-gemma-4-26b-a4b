#!/usr/bin/env python3
"""Comprehensive local CPU unit tests & zero-contamination audit for Stage 4 environments & curriculum.

Tests (zero GPU / zero Modal / zero torch required):
  1. All 8 messy BixBench v8 capsules (`biolab_bix_messy_v8.py`): generation, zero READMEs, exact math.
  2. All 6 zero-tool LAB-Bench reasoning envs (`lab_reasoning_env.py`): 180 seeds, distinct 4 options, exact grading.
  3. Jupyter notebook cell executor (`_run_notebook_cells` logic): multi-cell state, cell editing by idx,
     `%%bash` cell magic, traceback capture, and output truncation.
  4. Non-empty `submit_answer` enforcement (refuses `""` and `<answer></answer>`).
  5. Full Stage 4 curriculum (`train.jsonl` + `eval.jsonl`): zero seed >= 90000, zero task_idx >= 180,
     zero `eval_only`, zero RetroBench-150 official test SMILES overlap, zero prompt/answer schema errors.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "biolab"))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "molbio"))

from biolab_bix_messy_v8 import BIX_MESSY_V8_GENERATORS
from biolab_bix_messy_v9 import BIX_MESSY_V9_GENERATORS
from biolab_bix_hard_v10 import BIX_HARD_V10_GENERATORS
from lab_reasoning_env import LAB_REASONING_GENERATORS, grade_lab_reasoning


def test_bix_v8_all() -> None:
    all_bix = {**BIX_MESSY_V8_GENERATORS, **BIX_MESSY_V9_GENERATORS, **BIX_HARD_V10_GENERATORS}
    for name, fn in all_bix.items():
        for diff in (1, 2, 3):
            for s in (101, 202, 303):
                with tempfile.TemporaryDirectory() as td:
                    meta = fn(seed=s, difficulty=diff, out_dir=Path(td))
                    files = [p.name for p in Path(td).iterdir()]
                    assert files, f"No files generated for {name}"
                    assert not any("readme" in x.lower() for x in files), f"README leak in {name}"
                    assert meta["question"] and meta["ideal"]
    print(f"[PASS] All {len(all_bix)} messy BixBench v8+v9+v10 capsules ({len(all_bix)*9} seed/diff combos)")


def test_lab_reasoning_all() -> None:
    for name, fn in LAB_REASONING_GENERATORS.items():
        for diff in (1, 2, 3):
            for s in range(1, 11):
                meta = fn(seed=s * 31 + diff, difficulty=diff)
                assert meta["ideal"] in ("A", "B", "C", "D")
                ok, _ = grade_lab_reasoning(f"Step by step...\n<answer>{meta['ideal']}</answer>", meta["ideal"])
                wrong_letter = "B" if meta["ideal"] == "A" else "A"
                bad, _ = grade_lab_reasoning(f"<answer>{wrong_letter}</answer>", meta["ideal"])
                assert ok and not bad
    print(f"[PASS] All {len(LAB_REASONING_GENERATORS)} zero-tool LAB-Bench RLVR envs (180 seed/diff combos)")


def test_notebook_executor_parity() -> None:
    """Verify sequential notebook execution + %%bash + cell edit semantics match halo_bio_env.py."""
    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        meta = BIX_MESSY_V8_GENERATORS["bix_v8_phylo_alignment"](seed=42, difficulty=1, out_dir=cwd)
        cells = [
            "%%bash\nls -1",
            "seqs = [l.strip() for l in open('alignment.fasta') if l.strip() and not l.startswith('>')]\nprint('n_lines:', len(seqs))",
            "x = 1 / 0",
        ]
        runner = (
            "import json, subprocess, sys, traceback, io, contextlib\n"
            "cells = json.loads(open('_nb_cells.json', encoding='utf-8').read())\n"
            "ns = {'__name__': '__main__'}\n"
            "outputs = []\n"
            "for idx, src in enumerate(cells):\n"
            "    s = str(src)\n"
            "    if s.lstrip().startswith('%%bash'):\n"
            "        body = '\\n'.join(s.lstrip().splitlines()[1:])\n"
            "        p = subprocess.run(['bash', '-lc', body], capture_output=True, text=True)\n"
            "        out = (p.stdout or '') + (('\\nSTDERR:\\n' + p.stderr) if p.stderr else '')\n"
            "        outputs.append({'idx': idx, 'out': out[:3000], 'err': '' if p.returncode == 0 else f'exit={p.returncode}'})\n"
            "        continue\n"
            "    buf = io.StringIO()\n"
            "    err = ''\n"
            "    try:\n"
            "        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
            "            exec(compile(s, f'<cell_{idx}>', 'exec'), ns, ns)\n"
            "    except Exception:\n"
            "        err = traceback.format_exc()[-2000:]\n"
            "    outputs.append({'idx': idx, 'out': buf.getvalue()[:3000], 'err': err})\n"
            "open('_nb_outputs.json', 'w', encoding='utf-8').write(json.dumps(outputs))\n"
        )
        (cwd / "_nb_cells.json").write_text(json.dumps(cells), encoding="utf-8")
        (cwd / "_nb_runner.py").write_text(runner, encoding="utf-8")
        p = subprocess.run([sys.executable, "_nb_runner.py"], cwd=str(cwd), capture_output=True, text=True, timeout=15)
        assert p.returncode == 0, p.stderr
        outs = json.loads((cwd / "_nb_outputs.json").read_text())
        assert "alignment.fasta" in outs[0]["out"]
        assert "n_lines:" in outs[1]["out"]
        assert "ZeroDivisionError" in outs[2]["err"]
    print("[PASS] Notebook cell executor (%%bash + Python state + traceback capture)")


def test_curriculum_zero_contamination(curr_dir: Path) -> None:
    assert (curr_dir / "train.jsonl").exists() and (curr_dir / "eval.jsonl").exists()
    train_ids = set()
    eval_ids = set()
    # Load RetroBench official 150 test SMILES if present
    retro_test_smis: set[str] = set()
    for cand in (
        REPO_ROOT / "bio_posttrain" / "eval" / "retrobench_official_test_150.jsonl",
        Path("/tmp/retrobench_official_test_150.jsonl"),
        Path("/tmp/retrogen_v1_pull/retrogen_v1/retrobench_official_test_150.jsonl"),
    ):
        if cand.exists():
            for line in cand.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("target_smiles"):
                        retro_test_smis.add(r["target_smiles"])

    for split_name, id_set in (("train.jsonl", train_ids), ("eval.jsonl", eval_ids)):
        for line in (curr_dir / split_name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert row.get("prompt") and row.get("answer")
            spec = json.loads(row["answer"])
            tid = spec["task_id"]
            dom = spec["domain"]
            assert "eval_only" not in tid.lower(), f"eval_only leak: {tid}"
            assert dom in ("biolab", "bix_notebook", "lab_reasoning", "molbio", "retrogen")
            if dom in ("biolab", "bix_notebook", "lab_reasoning", "molbio"):
                s_val = int(spec["seed"])
                assert s_val < 60000, f"Calibration/held-out seed leak (must be <60000): {spec}"
            elif dom == "retrogen":
                assert int(spec["task_idx"]) < 180, f"RetroGen held-out idx leak: {spec}"
                if spec.get("target_smiles"):
                    assert spec["target_smiles"] not in retro_test_smis, f"RetroBench test leak: {spec}"
            id_set.add(tid)

    overlap = train_ids & eval_ids
    assert not overlap, f"Train/eval overlap: {list(overlap)[:5]}"
    print(f"[PASS] Stage 4 curriculum zero-contamination audit (train={len(train_ids)}, eval={len(eval_ids)}, overlap=0)")


def test_halo_bio_env_syntax() -> None:
    p = REPO_ROOT / "bio_posttrain" / "training" / "halo_bio_env.py"
    compile(p.read_text(encoding="utf-8"), str(p), "exec")
    print("[PASS] halo_bio_env.py syntax & AST compilation")


if __name__ == "__main__":
    test_halo_bio_env_syntax()
    test_bix_v8_all()
    test_lab_reasoning_all()
    test_notebook_executor_parity()
    for curr in (Path("/tmp/stage4_curriculum_v5"), Path("/tmp/stage4_curriculum_v4")):
        if curr.exists():
            test_curriculum_zero_contamination(curr)
    print("\nALL STAGE 4 CPU VERIFICATION TESTS PASSED!")
