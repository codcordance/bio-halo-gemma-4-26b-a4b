#!/usr/bin/env python3
"""Bit-exact XOR+zlib delta checkpoint packer & unpacker for fast HF checkpoint sync.

Full-param RL updates (`lr ~ 7e-7`) modify <1-3% of bf16 weights per 5-20 steps, so
`XOR(ckpt_bytes, base_bytes)` compressed with `zlib` shrinks a 52 GB safetensors checkpoint
to ~0.5-2.5 GB (20x-100x smaller!) while guaranteeing 100% SHA256 bit-exact reconstruction
against `base_dir` (e.g. `stage6-step40`).

Usage:
  Pack & upload:
    python3 delta_checkpoint.py pack \
      --base-dir /data/checkpoints/stage6-step40 \
      --ckpt-dir /data/checkpoints/stage7-env-grpo-v8-off0/checkpoint-5 \
      --out-dir /tmp/delta_stage7-step5 \
      --base-rev stage6-step40 \
      --hf-repo hackhalogemmabio/halo-ft-gemma-bio-datasets \
      --hf-subdir stage7_deltas/stage7-step5

  Download & bit-exact reconstruct:
    python3 delta_checkpoint.py unpack \
      --base-dir /data/checkpoints/stage6-step40 \
      --delta-dir /data/stage7_deltas/stage7-step5 \
      --out-dir /data/checkpoints/stage7-step5
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zlib

import numpy as np

SKIP_PREFIXES = ("optimizer", "scheduler", "rng_state", "scaler", "README")
CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB streaming chunks (low RAM, high CPU cache hit)


def _pack_one_shard(args: tuple[str, str, str, int]) -> dict:
    base_path_s, ckpt_path_s, out_path_s, level = args
    base_p = Path(base_path_s)
    ckpt_p = Path(ckpt_path_s)
    out_p = Path(out_path_s)
    t0 = time.time()
    ckpt_size = ckpt_p.stat().st_size
    base_size = base_p.stat().st_size if base_p.exists() else 0
    sha_ckpt = hashlib.sha256()
    comp = zlib.compressobj(level=level)

    with open(ckpt_p, "rb") as fc, open(out_p, "wb") as fo:
        fb = open(base_p, "rb") if base_p.exists() else None
        try:
            offset = 0
            while offset < ckpt_size:
                c_buf = fc.read(CHUNK_BYTES)
                if not c_buf:
                    break
                sha_ckpt.update(c_buf)
                n = len(c_buf)
                b_buf = fb.read(n) if fb is not None else b""
                if len(b_buf) < n:
                    b_buf = b_buf + b"\x00" * (n - len(b_buf))
                a_c = np.frombuffer(c_buf, dtype=np.uint8)
                a_b = np.frombuffer(b_buf, dtype=np.uint8)
                x = np.bitwise_xor(a_c, a_b).tobytes()
                fo.write(comp.compress(x))
                offset += n
            fo.write(comp.flush())
        finally:
            if fb is not None:
                fb.close()

    delta_size = out_p.stat().st_size
    return {
        "name": ckpt_p.name,
        "delta_name": out_p.name,
        "ckpt_size": ckpt_size,
        "base_size": base_size,
        "delta_size": delta_size,
        "sha256": sha_ckpt.hexdigest(),
        "elapsed_s": round(time.time() - t0, 2),
    }


def _unpack_one_shard(args: tuple[str, str, str, dict]) -> dict:
    base_path_s, delta_path_s, out_path_s, meta = args
    base_p = Path(base_path_s)
    delta_p = Path(delta_path_s)
    out_p = Path(out_path_s)
    t0 = time.time()
    expected_size = int(meta["ckpt_size"])
    expected_sha = str(meta["sha256"])

    decomp = zlib.decompressobj()
    sha_out = hashlib.sha256()
    written = 0

    with open(delta_p, "rb") as fd, open(out_p, "wb") as fo:
        fb = open(base_p, "rb") if base_p.exists() else None
        try:
            pending = bytearray()
            while True:
                raw = fd.read(16 * 1024 * 1024)
                if not raw:
                    pending.extend(decomp.flush())
                    if pending:
                        n = len(pending)
                        b_buf = fb.read(n) if fb is not None else b""
                        if len(b_buf) < n:
                            b_buf = b_buf + b"\x00" * (n - len(b_buf))
                        out_b = np.bitwise_xor(
                            np.frombuffer(pending, dtype=np.uint8),
                            np.frombuffer(b_buf, dtype=np.uint8),
                        ).tobytes()
                        fo.write(out_b)
                        sha_out.update(out_b)
                        written += n
                        pending.clear()
                    break
                pending.extend(decomp.decompress(raw))
                while len(pending) >= CHUNK_BYTES:
                    chunk = bytes(pending[:CHUNK_BYTES])
                    del pending[:CHUNK_BYTES]
                    b_buf = fb.read(CHUNK_BYTES) if fb is not None else b""
                    if len(b_buf) < CHUNK_BYTES:
                        b_buf = b_buf + b"\x00" * (CHUNK_BYTES - len(b_buf))
                    out_b = np.bitwise_xor(
                        np.frombuffer(chunk, dtype=np.uint8),
                        np.frombuffer(b_buf, dtype=np.uint8),
                    ).tobytes()
                    fo.write(out_b)
                    sha_out.update(out_b)
                    written += CHUNK_BYTES
        finally:
            if fb is not None:
                fb.close()

    got_sha = sha_out.hexdigest()
    assert written == expected_size, f"{out_p.name}: size mismatch {written} != {expected_size}"
    assert got_sha == expected_sha, f"{out_p.name}: SHA256 mismatch {got_sha} != {expected_sha}"
    return {"name": out_p.name, "size": written, "sha256": got_sha, "elapsed_s": round(time.time() - t0, 2)}


def pack_checkpoint(
    base_dir: Path,
    ckpt_dir: Path,
    out_dir: Path,
    base_rev: str,
    level: int = 3,
    workers: int = 12,
    hf_repo: str | None = None,
    hf_subdir: str | None = None,
    hf_repo_type: str = "model",
    hf_revision: str = "stage7-deltas",
) -> dict:
    t0 = time.time()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    shard_jobs = []
    copied_meta = []
    for item in sorted(ckpt_dir.iterdir()):
        if item.is_dir() or any(item.name.startswith(p) for p in SKIP_PREFIXES) or item.name.endswith(".pt"):
            continue
        if item.name.endswith(".safetensors"):
            shard_jobs.append((
                str(base_dir / item.name),
                str(item),
                str(out_dir / (item.name + ".xor.zlib")),
                level,
            ))
        else:
            shutil.copy2(item, out_dir / item.name)
            copied_meta.append(item.name)

    for fn in ("tokenizer.json", "tokenizer_config.json", "processor_config.json", "generation_config.json", "chat_template.jinja"):
        if not (out_dir / fn).exists() and (base_dir / fn).exists():
            shutil.copy2(base_dir / fn, out_dir / fn)
            copied_meta.append(fn)

    with ProcessPoolExecutor(max_workers=min(workers, max(1, len(shard_jobs)))) as ex:
        shards = list(ex.map(_pack_one_shard, shard_jobs))

    total_orig = sum(s["ckpt_size"] for s in shards)
    total_delta = sum(s["delta_size"] for s in shards)
    manifest = {
        "base_rev": base_rev,
        "ckpt_name": ckpt_dir.name,
        "total_orig_bytes": total_orig,
        "total_delta_bytes": total_delta,
        "compression_ratio": round(total_orig / max(1, total_delta), 2),
        "meta_files": sorted(set(copied_meta)),
        "shards": shards,
        "pack_elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "delta_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DELTA PACK OK] {ckpt_dir.name}: {total_orig/1e9:.2f} GB -> {total_delta/1e9:.2f} GB "
        f"({manifest['compression_ratio']}x smaller) in {manifest['pack_elapsed_s']}s",
        flush=True,
    )

    if hf_repo and hf_subdir:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        from huggingface_hub import CommitOperationAdd, HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        if hf_revision and hf_revision != "main":
            api.create_branch(repo_id=hf_repo, branch=hf_revision, repo_type=hf_repo_type, exist_ok=True)
        t_up = time.time()
        all_files = sorted(p for p in out_dir.iterdir() if p.is_file())
        pairs = [
            (fp, CommitOperationAdd(path_in_repo=f"{hf_subdir}/{fp.name}", path_or_fileobj=str(fp)))
            for fp in all_files
        ]

        def _preupload(pair: tuple[Path, CommitOperationAdd]) -> CommitOperationAdd:
            fp, op = pair
            sz_mb = fp.stat().st_size / 1e6
            ts = time.time()
            api.preupload_lfs_files(repo_id=hf_repo, additions=[op], repo_type=hf_repo_type)
            print(f"  [PREUPLOAD OK] {fp.name} ({sz_mb:.1f} MB) in {time.time()-ts:.1f}s", flush=True)
            return op

        # 12 parallel LFS streams bypass per-TCP-connection throttling (~9x faster on Brev!)
        with ThreadPoolExecutor(max_workers=min(12, max(1, len(pairs)))) as ex:
            ops = list(ex.map(_preupload, pairs))

        api.create_commit(
            repo_id=hf_repo,
            repo_type=hf_repo_type,
            revision=hf_revision,
            operations=ops,
            commit_message=f"Bit-exact delta checkpoint {hf_subdir} ({total_delta/1e9:.2f} GB vs {total_orig/1e9:.2f} GB)",
        )
        print(
            f"[DELTA UPLOAD OK] {hf_repo}@{hf_revision}/{hf_subdir} ({total_delta/1e9:.2f} GB) in {time.time()-t_up:.1f}s!",
            flush=True,
        )
    return manifest


def unpack_checkpoint(base_dir: Path, delta_dir: Path, out_dir: Path, workers: int = 12) -> dict:
    t0 = time.time()
    manifest = json.loads((delta_dir / "delta_manifest.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in delta_dir.iterdir():
        if item.is_file() and not item.name.endswith(".xor.zlib") and item.name != "delta_manifest.json":
            shutil.copy2(item, out_dir / item.name)
    (out_dir / "README.md").write_text("# Gemma-4 26B A4B Bio Checkpoint\n\nGated research checkpoint.\n", encoding="utf-8")

    jobs = [
        (
            str(base_dir / s["name"]),
            str(delta_dir / s["delta_name"]),
            str(out_dir / s["name"]),
            s,
        )
        for s in manifest["shards"]
    ]
    with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as ex:
        res = list(ex.map(_unpack_one_shard, jobs))
    print(f"[DELTA UNPACK OK] {len(res)} shards SHA256-verified bit-exact in {time.time()-t0:.1f}s -> {out_dir}", flush=True)
    return {"shards": res, "elapsed_s": round(time.time() - t0, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_pack = sub.add_parser("pack")
    p_pack.add_argument("--base-dir", type=Path, required=True)
    p_pack.add_argument("--ckpt-dir", type=Path, required=True)
    p_pack.add_argument("--out-dir", type=Path, required=True)
    p_pack.add_argument("--base-rev", type=str, default="stage6-step40")
    p_pack.add_argument("--level", type=int, default=3)
    p_pack.add_argument("--workers", type=int, default=12)
    p_pack.add_argument("--hf-repo", type=str, default=None)
    p_pack.add_argument("--hf-subdir", type=str, default=None)
    p_pack.add_argument("--hf-repo-type", type=str, default="model")
    p_pack.add_argument("--hf-revision", type=str, default="stage7-deltas")

    p_unp = sub.add_parser("unpack")
    p_unp.add_argument("--base-dir", type=Path, required=True)
    p_unp.add_argument("--delta-dir", type=Path, required=True)
    p_unp.add_argument("--out-dir", type=Path, required=True)
    p_unp.add_argument("--workers", type=int, default=12)

    args = ap.parse_args()
    if args.cmd == "pack":
        pack_checkpoint(
            args.base_dir, args.ckpt_dir, args.out_dir, args.base_rev,
            args.level, args.workers, args.hf_repo, args.hf_subdir,
            args.hf_repo_type, args.hf_revision,
        )
    else:
        unpack_checkpoint(args.base_dir, args.delta_dir, args.out_dir, args.workers)


if __name__ == "__main__":
    main()
