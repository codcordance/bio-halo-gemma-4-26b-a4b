"""Track and stop explicitly named Modal apps before Rémy's spending threshold."""

import argparse
import datetime
import json
import logging
import subprocess
import time
from pathlib import Path

logger = logging.getLogger(__name__)

CPU_RATE = 0.00003508
H200_RATE = 4.54 / 3600 + 8 * 0.0000131 + 48 * 0.00000222
MODAL = str(Path.home() / ".local/bin/modal")


def timestamp():
    return datetime.datetime.now(datetime.UTC)


def estimate_cost(containers, now):
    total = 0.0
    for record in containers.values():
        start = datetime.datetime.fromisoformat(record["started_at_utc"])
        stop = datetime.datetime.fromisoformat(record["stopped_at_utc"]) if record.get("stopped_at_utc") else now
        total += max(0, (stop - start).total_seconds()) * record["rate_usd_per_second"]
    return total


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-id", action="append", default=[])
    parser.add_argument("--gpu-app-id", action="append", default=[])
    parser.add_argument("--state", type=Path, default=Path.home() / "bio_calib_runs/remy/modal_containers.json")
    parser.add_argument("--ledger", type=Path, default=Path.home() / "bio_calib_runs/remy/budget.jsonl")
    parser.add_argument("--prior-untracked-usd", type=float, default=0)
    parser.add_argument("--stop-usd", type=float, default=45)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    watched = set(args.app_id) | set(args.gpu_app_id)
    if not watched or any(not value.startswith("ap-") for value in watched):
        parser.error("Explicit Modal app IDs beginning ap- are required")
    if args.prior_untracked_usd < 0 or not 0 < args.stop_usd <= 45:
        parser.error("Prior cost must be nonnegative and stop threshold must be at most $45")
    state = json.loads(args.state.read_text()) if args.state.exists() else {"containers": {}}
    containers = state["containers"]
    args.state.parent.mkdir(parents=True, exist_ok=True)
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    stopping = False
    while True:
        now = timestamp()
        try:
            process = subprocess.run([MODAL, "container", "list", "--json"], capture_output=True, text=True, timeout=30, check=True)
            observed = json.loads(process.stdout)
            if not isinstance(observed, list):
                raise TypeError("unexpected_container_list")
        except (subprocess.SubprocessError, TypeError, ValueError, OSError) as error:
            observed = None
            logger.info(json.dumps({"event": "observation_failed", "error_type": type(error).__name__}))
        events = []
        if observed is not None:
            active = {row["container_id"]: row for row in observed if row.get("app_id") in watched}
            for container_id, row in active.items():
                if container_id in containers:
                    record = containers[container_id]
                    try:
                        metadata_start = datetime.datetime.fromisoformat(row.get("start_time", ""))
                        if metadata_start.tzinfo is None:
                            raise ValueError("missing_timezone")
                    except (TypeError, ValueError):
                        continue
                    record["metadata_started_at_utc"] = metadata_start.isoformat()
                    conservative_start = datetime.datetime.fromisoformat(record["started_at_utc"])
                    if metadata_start < conservative_start:
                        record["started_at_utc"] = metadata_start.isoformat()
                        record["start_time_estimated"] = False
                        events.append({"event": "h200_container_runtime" if record["gpu"] else "cpu_container_runtime", "container_id": container_id,
                                       "started_at_utc": record["started_at_utc"], "stopped_at_utc": None, "seconds": None})
                    continue
                gpu = row["app_id"] in args.gpu_app_id
                try:
                    start_time = datetime.datetime.fromisoformat(row.get("start_time", ""))
                    if start_time.tzinfo is None:
                        raise ValueError("missing_timezone")
                    start_estimated = False
                except (TypeError, ValueError):
                    start_time = now
                    start_estimated = True
                record = {
                    "container_id": container_id, "app_id": row["app_id"], "gpu": gpu,
                    "started_at_utc": start_time.isoformat(), "start_time_estimated": start_estimated,
                    "metadata_started_at_utc": None if start_estimated else start_time.isoformat(),
                    "stopped_at_utc": None, "rate_usd_per_second": H200_RATE if gpu else CPU_RATE,
                }
                containers[container_id] = record
                events.append({"event": "h200_container_runtime" if gpu else "cpu_container_runtime", "container_id": container_id,
                               "started_at_utc": record["started_at_utc"], "stopped_at_utc": None, "seconds": None})
            for container_id, record in containers.items():
                if record["app_id"] not in watched or record.get("stopped_at_utc") or container_id in active:
                    continue
                record["stopped_at_utc"] = now.isoformat()
                seconds = max(0, (now - datetime.datetime.fromisoformat(record["started_at_utc"])).total_seconds())
                events.append({"event": "h200_container_runtime" if record["gpu"] else "cpu_container_runtime", "container_id": container_id,
                               "started_at_utc": record["started_at_utc"], "stopped_at_utc": record["stopped_at_utc"], "seconds": seconds})
        # Reserve one minute for observation and app termination latency.
        cost = estimate_cost(containers, now) + args.prior_untracked_usd
        reserve = sum(record["rate_usd_per_second"] * 60 for record in containers.values() if not record.get("stopped_at_utc"))
        state.update({"updated_at_utc": now.isoformat(), "watched_app_ids": sorted(watched),
                      "estimated_usd": cost, "shutdown_reserve_usd": reserve,
                      "prior_untracked_usd": args.prior_untracked_usd, "observation_verified": observed is not None})
        temp = args.state.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(args.state)
        if events:
            with args.ledger.open("a") as stream:
                for event in events:
                    stream.write(json.dumps(event) + "\n")
        if cost + reserve >= args.stop_usd:
            stopping = True
            for app_id in sorted(watched):
                try:
                    process = subprocess.run([MODAL, "app", "stop", "-y", app_id], capture_output=True, text=True, timeout=30, check=False)
                    logger.info(json.dumps({"event": "budget_stop", "app_id": app_id, "exit_code": process.returncode}))
                except (subprocess.SubprocessError, OSError) as error:
                    logger.info(json.dumps({"event": "budget_stop_failed", "app_id": app_id, "error_type": type(error).__name__}))
        logger.info(json.dumps({"event": "budget_observation", "estimated_usd": cost,
                          "active_watched_containers": sum(not row.get("stopped_at_utc") for row in containers.values()),
                          "shutdown_reserve_usd": reserve}))
        if args.once or stopping and observed is not None and not active:
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
