"""The ``biosynthlead`` command line.

Endpoints, asset directories, scratch storage, concurrency, timeouts and the model
revision are all configured here or by environment variable — never in code — so the
same configuration moves to another host or to a cloud endpoint unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from biosynthleadenv import __version__

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=1, sort_keys=True, default=str))


# --------------------------------------------------------------------------- assets
def cmd_assets_build(args: argparse.Namespace) -> int:
    from biosynthleadenv.assets.build import BuildError, build_release
    from biosynthleadenv.manifest import load_manifest

    manifest = load_manifest(args.manifest) if args.manifest else None
    if manifest is None:
        from biosynthleadenv.manifest import default_manifest

        manifest = default_manifest()
    try:
        result = build_release(
            args.release,
            manifest,
            offline=args.offline,
            strict=not args.no_strict,
            max_chembl_records=args.max_chembl_records,
            flux_capacity=not args.no_flux_capacity,
        )
    except BuildError as exc:
        print(f"asset build failed:\n{exc}", file=sys.stderr)
        return EXIT_FAIL
    _print(
        {
            "release": result.release,
            "directory": str(result.directory),
            "catalog": {
                "reactions": result.report["catalog"]["reactions"],
                "per_family": result.report["catalog"]["per_family"],
                "thermodynamic_coverage": result.report["catalog"]["thermodynamic_coverage"][
                    "rate"
                ],
            },
            "metabolites": {
                "mapped": result.report["metabolites"]["mapped"],
                "cytosolic_mapped": result.report["metabolites"]["cytosolic_mapped"],
            },
            "model_baseline": result.report["model_baseline"],
            "pharmacology_targets": len(result.report["pharmacology"]["targets"]),
        }
    )
    return EXIT_OK


def cmd_assets_verify(args: argparse.Namespace) -> int:
    from biosynthleadenv.assets.paths import release_dir
    from biosynthleadenv.assets.release import ReleaseError, verify_release

    try:
        mismatches = verify_release(release_dir(args.release), strict=False)
    except ReleaseError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_FAIL
    _print(
        {
            "release": args.release,
            "directory": str(release_dir(args.release)),
            "ok": not mismatches,
            "mismatches": mismatches,
        }
    )
    return EXIT_OK if not mismatches else EXIT_FAIL


# ---------------------------------------------------------------------------- tasks
def cmd_tasks_generate(args: argparse.Namespace) -> int:
    from biosynthleadenv.assets.release import load_release
    from biosynthleadenv.generate.driver import run_generation
    from biosynthleadenv.manifest import DEFAULT_MANIFEST_PATH, load_manifest

    release = load_release(args.release)
    # The rung decision is made from the *authored* manifest so a previous run's switch
    # cannot compound; the generator writes the new decision back into the release.
    manifest = load_manifest(args.manifest or DEFAULT_MANIFEST_PATH)
    report = run_generation(
        release,
        manifest,
        out_dir=args.out,
        node_cap=args.node_cap,
        max_fba_per_panel=args.max_fba_per_panel,
        max_tasks_per_panel=args.max_tasks_per_panel,
        recovery_fba=args.recovery_fba,
    )
    _print(
        {
            "written": report["written"],
            "achieved_vs_target": report["achieved_vs_target"],
            "rung_decision": report["ood"]["rung_decision"],
            "reward_fit": report["reward_fit"].get("selected"),
            "report": str(Path(args.out) / "GENERATION_REPORT.json"),
        }
    )
    return EXIT_OK


def cmd_tasks_list(args: argparse.Namespace) -> int:
    from biosynthleadenv.env import Environment

    environment = Environment.load(release=args.release, tasks_dir=args.tasks)
    records = environment.tasks(args.split)
    _print(
        {
            "split": args.split,
            "count": len(records),
            "underpowered": any(record.private.underpowered for record in records),
            "tasks": [
                {
                    "task_id": record.task_id,
                    "mode": record.public.mode,
                    "on_target": record.public.on_target["target_id"],
                    "max_foreign_enzymes": record.public.advertised_max_foreign_enzymes,
                    "reference_solutions": len(record.private.reference_solutions),
                }
                for record in records[: args.limit]
            ],
        }
    )
    return EXIT_OK


def cmd_tasks_show(args: argparse.Namespace) -> int:
    from biosynthleadenv.env import Environment
    from biosynthleadenv.tasks.records import public_view

    environment = Environment.load(release=args.release, tasks_dir=args.tasks)
    task = environment.task(args.task_id, split=args.split)
    _print({"public": public_view(task), "private_included": False})
    return EXIT_OK


def cmd_fixtures(args: argparse.Namespace) -> int:
    from biosynthleadenv.env import Environment
    from biosynthleadenv.generate.fixtures import build_corpus, write_corpus

    environment = Environment.load(release=args.release, tasks_dir=args.tasks)
    corpus = build_corpus(environment, target=args.target)
    path = write_corpus(args.out, corpus)
    _print({"path": str(path), "size": len(corpus.cases), "by_mutation": corpus.by_mutation()})
    return EXIT_OK


# ----------------------------------------------------------------------- selfcheck
def cmd_selfcheck(args: argparse.Namespace) -> int:
    from biosynthleadenv.cli.selfcheck import run_selfcheck

    ok, outcomes, report = run_selfcheck(
        release=args.release, tasks_dir=args.tasks, verbose=args.verbose
    )
    for outcome in outcomes:
        print(outcome.line())
    if args.json:
        _print(report)
    print(f"\nselfcheck: {'PASS' if ok else 'FAIL'} ({report['wall_clock_s']}s)")
    return EXIT_OK if ok else EXIT_FAIL


# --------------------------------------------------------------------------- serve
def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from biosynthleadenv.server.app import create_app

    app = create_app(release=args.release, tasks_dir=args.tasks, verify_assets=args.verify_assets)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return EXIT_OK


# ------------------------------------------------------------------------ episodes
def cmd_episode(args: argparse.Namespace) -> int:
    from biosynthleadenv.env import Environment
    from biosynthleadenv.eval.runner import EvalConfig, build_client
    from biosynthleadenv.inference.rollout import run_episode

    environment = Environment.load(release=args.release, tasks_dir=args.tasks)
    task = environment.task(args.task_id, split=args.split)
    config = EvalConfig(
        split=args.split or task.private.split,
        endpoint=args.endpoint,
        model=args.model,
        stub=args.stub,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        request_timeout_s=args.request_timeout,
    )
    client = build_client(config)
    session = environment.make_session(task)
    result = run_episode(session, client, deadline_s=args.timeout)
    payload = {"summary": result.summary, "turns": result.turns, "error": result.error}
    if args.show_calls:
        payload["calls"] = result.call_log
    if args.out:
        Path(args.out).write_text(
            json.dumps(result.to_dict(), indent=1, sort_keys=True, default=str), encoding="utf-8"
        )
        payload["artifact"] = args.out
    _print(payload)
    return EXIT_OK if not result.error else EXIT_FAIL


def cmd_eval(args: argparse.Namespace) -> int:
    from biosynthleadenv.eval.runner import EvalConfig, run_eval

    config = EvalConfig(
        split=args.split,
        limit=args.limit,
        task_ids=tuple(args.task_id or ()),
        endpoint=args.endpoint,
        model=args.model,
        stub=args.stub,
        workers=args.workers,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        release=args.release,
        tasks_dir=args.tasks,
        runs_root=args.runs,
        resume=args.resume,
        episode_timeout_s=args.timeout,
        request_timeout_s=args.request_timeout,
        max_turns=args.max_turns,
    )
    summary = run_eval(config, run_id=args.run_id)
    _print(summary)
    return EXIT_OK


def cmd_verify(args: argparse.Namespace) -> int:
    from biosynthleadenv.env import Environment
    from biosynthleadenv.eval.runner import replay_submission

    environment = Environment.load(release=args.release, tasks_dir=args.tasks)
    payload = (
        json.loads(Path(args.submission).read_text(encoding="utf-8"))
        if args.submission
        else None
    )
    _print(replay_submission(environment, args.task_id, payload, split=args.split))
    return EXIT_OK


def cmd_replay(args: argparse.Namespace) -> int:
    from biosynthleadenv.env import Environment
    from biosynthleadenv.eval.runner import replay_reference_solution

    environment = Environment.load(release=args.release, tasks_dir=args.tasks)
    result = replay_reference_solution(
        environment, args.task_id, index=args.index, split=args.split
    )
    _print(result)
    return EXIT_OK if result["passes"] else EXIT_FAIL


def cmd_identity(args: argparse.Namespace) -> int:
    from biosynthleadenv.inference.client import (
        InferenceClient,
        InferenceError,
        context_preflight,
    )
    from biosynthleadenv.inference.stub import StubClient
    from biosynthleadenv.tools.schemas import openai_tools

    client = (
        StubClient()
        if args.stub
        else InferenceClient(endpoint=args.endpoint, model=args.model)
    )
    try:
        identity = client.identity()
        probe = client.complete(
            [
                {
                    "role": "system",
                    "content": "You must answer with a single tool call and no prose.",
                },
                {
                    "role": "user",
                    "content": "Search for native scaffolds matching 'tyrosine'.",
                },
            ],
            openai_tools(),
        )
        identity["tool_parsing_ok"] = bool(probe.tool_calls)
        identity["tool_calls_seen"] = [
            (call.get("function") or {}).get("name") for call in probe.tool_calls
        ]
        identity["finish_reason"] = probe.finish_reason
        identity["context_preflight"] = context_preflight(
            identity.get("context_window") or {},
            getattr(client, "max_tokens", 2048),
        )
    except InferenceError as exc:
        print(f"endpoint check failed: {exc}", file=sys.stderr)
        return EXIT_FAIL
    _print(identity)
    preflight = identity.get("context_preflight") or {}
    if preflight.get("sufficient") is False:
        # Worth failing on: an endpoint whose context cannot hold an episode produces a
        # bare HTTP 400 four turns in, which reads like a model failure and is not one.
        print(f"context preflight failed: {preflight.get('advice')}", file=sys.stderr)
        return EXIT_FAIL
    return EXIT_OK if identity.get("tool_parsing_ok") else EXIT_FAIL


def cmd_info(args: argparse.Namespace) -> int:
    from biosynthleadenv.env import Environment
    from biosynthleadenv.halo_adapter.eval_shim import registration_status

    environment = Environment.load(release=args.release, tasks_dir=args.tasks)
    _print(
        {
            "version": __version__,
            **environment.report_header(),
            "catalog_size": len(environment.release.reactions),
            "splits": {
                split: len(environment.tasks(split))
                for split in environment.available_splits()
            },
            "fingerprint": environment.fingerprint(),
            "halo": registration_status(),
        }
    )
    return EXIT_OK


def cmd_reward_fit(args: argparse.Namespace) -> int:
    from biosynthleadenv.env import Environment
    from biosynthleadenv.generate.reward_fit import fit_reward_scales

    environment = Environment.load(release=args.release, tasks_dir=args.tasks)
    fit = fit_reward_scales(environment.tasks("train"), environment.manifest)
    payload = {"values": fit.values, "diagnostics": fit.diagnostics}
    if args.write:
        import yaml

        from biosynthleadenv.manifest.loader import REWARD_FIT_FILENAME

        target = Path(environment.release.directory) / REWARD_FIT_FILENAME
        target.write_text(yaml.safe_dump(fit.to_yaml_mapping(), sort_keys=True), encoding="utf-8")
        payload["written"] = str(target)
    _print(payload)
    return EXIT_OK


# --------------------------------------------------------------------------- parser
def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--release", default="v1", help="Asset release version.")
    parser.add_argument("--tasks", default="tasks", help="Directory holding task splits.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biosynthlead",
        description="BioSynthLeadEnv: a verifiable environment for biosynthetic lead design.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    assets = subparsers.add_parser("assets", help="Build and verify asset releases.")
    assets_sub = assets.add_subparsers(dest="assets_command", required=True)
    build = assets_sub.add_parser("build", help="Fetch sources and build a frozen release.")
    build.add_argument("--release", default="v1")
    build.add_argument("--manifest", default=None, help="Manifest path override.")
    build.add_argument("--offline", action="store_true", help="Fail instead of fetching.")
    build.add_argument(
        "--no-strict",
        action="store_true",
        help="Write the release even if catalog validation finds problems.",
    )
    build.add_argument("--max-chembl-records", type=int, default=600, dest="max_chembl_records")
    build.add_argument(
        "--no-flux-capacity",
        action="store_true",
        dest="no_flux_capacity",
        help="Skip the per-seed native flux capacity LPs (one solve per seed).",
    )
    build.set_defaults(func=cmd_assets_build)
    verify = assets_sub.add_parser("verify", help="Re-check every recorded checksum.")
    verify.add_argument("--release", default="v1")
    verify.set_defaults(func=cmd_assets_verify)

    tasks = subparsers.add_parser("tasks", help="Generate and inspect task sets.")
    tasks_sub = tasks.add_subparsers(dest="tasks_command", required=True)
    generate = tasks_sub.add_parser("generate", help="Generate every task set from the release.")
    generate.add_argument("--release", default="v1")
    generate.add_argument("--manifest", default=None)
    generate.add_argument("--out", default="tasks")
    generate.add_argument("--node-cap", type=int, default=None, dest="node_cap")
    generate.add_argument("--max-fba-per-panel", type=int, default=250, dest="max_fba_per_panel")
    generate.add_argument(
        "--max-tasks-per-panel", type=int, default=250, dest="max_tasks_per_panel"
    )
    generate.add_argument("--recovery-fba", type=int, default=200, dest="recovery_fba")
    generate.set_defaults(func=cmd_tasks_generate)
    listing = tasks_sub.add_parser("list", help="List a split's tasks.")
    _add_common(listing)
    listing.add_argument("--split", default="val")
    listing.add_argument("--limit", type=int, default=20)
    listing.set_defaults(func=cmd_tasks_list)
    show = tasks_sub.add_parser("show", help="Print one task's public view.")
    _add_common(show)
    show.add_argument("--task-id", required=True, dest="task_id")
    show.add_argument("--split", default=None)
    show.set_defaults(func=cmd_tasks_show)

    fixtures = subparsers.add_parser("fixtures", help="Generate the fixture corpus.")
    _add_common(fixtures)
    fixtures.add_argument("--out", default="tests/fixtures/corpus.json")
    fixtures.add_argument("--target", type=int, default=200)
    fixtures.set_defaults(func=cmd_fixtures)

    selfcheck = subparsers.add_parser("selfcheck", help="Run every release gate.")
    _add_common(selfcheck)
    selfcheck.add_argument("--json", action="store_true", help="Print the full report.")
    selfcheck.add_argument("--verbose", action="store_true")
    selfcheck.set_defaults(func=cmd_selfcheck)

    serve = subparsers.add_parser("serve", help="Run the environment server.")
    _add_common(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--log-level", default="info", dest="log_level")
    serve.add_argument("--verify-assets", action="store_true", dest="verify_assets")
    serve.set_defaults(func=cmd_serve)

    episode = subparsers.add_parser("episode", help="Run one episode against an endpoint.")
    _add_common(episode)
    episode.add_argument("--task-id", required=True, dest="task_id")
    episode.add_argument("--split", default=None)
    episode.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL.")
    episode.add_argument("--model", default=None, help="Served model id, or a substring of it.")
    episode.add_argument("--stub", action="store_true", help="Use the no-GPU stub policy.")
    episode.add_argument("--temperature", type=float, default=0.2)
    episode.add_argument("--max-tokens", type=int, default=2048, dest="max_tokens")
    episode.add_argument(
        "--timeout", type=float, default=None, help="Wall-clock deadline in seconds."
    )
    episode.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        dest="request_timeout",
        help="Read timeout for a single completion request, in seconds.",
    )
    episode.add_argument("--show-calls", action="store_true", dest="show_calls")
    episode.add_argument("--out", default=None, help="Write the full episode artifact here.")
    episode.set_defaults(func=cmd_episode)

    evaluate = subparsers.add_parser("eval", help="Run an eval suite over a split.")
    _add_common(evaluate)
    evaluate.add_argument("--split", default="val")
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--task-id", action="append", dest="task_id")
    evaluate.add_argument("--endpoint", default=None)
    evaluate.add_argument("--model", default=None)
    evaluate.add_argument("--stub", action="store_true")
    evaluate.add_argument("--workers", type=int, default=1)
    evaluate.add_argument("--temperature", type=float, default=0.2)
    evaluate.add_argument("--max-tokens", type=int, default=2048, dest="max_tokens")
    evaluate.add_argument("--runs", default="runs", help="Root directory for run artifacts.")
    evaluate.add_argument("--run-id", default=None, dest="run_id")
    evaluate.add_argument("--resume", action="store_true")
    evaluate.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Wall-clock deadline for one episode, in seconds.",
    )
    evaluate.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        dest="request_timeout",
        help="Read timeout for a single completion request, in seconds.",
    )
    evaluate.add_argument(
        "--max-turns",
        type=int,
        default=None,
        dest="max_turns",
        help="Hard cap on assistant turns per episode.",
    )
    evaluate.set_defaults(func=cmd_eval)

    verify_cmd = subparsers.add_parser("verify", help="Score a stored submission directly.")
    _add_common(verify_cmd)
    verify_cmd.add_argument("--task-id", required=True, dest="task_id")
    verify_cmd.add_argument("--split", default=None)
    verify_cmd.add_argument("--submission", default=None, help="JSON file; omit for no submission.")
    verify_cmd.set_defaults(func=cmd_verify)

    replay = subparsers.add_parser("replay", help="Replay a task's reference solution.")
    _add_common(replay)
    replay.add_argument("--task-id", required=True, dest="task_id")
    replay.add_argument("--split", default=None)
    replay.add_argument("--index", type=int, default=0)
    replay.set_defaults(func=cmd_replay)

    identity = subparsers.add_parser(
        "identity", help="Check model identity, chat template and tool parsing."
    )
    identity.add_argument("--endpoint", default="http://localhost:1234/v1")
    identity.add_argument("--model", default=None)
    identity.add_argument("--stub", action="store_true")
    identity.set_defaults(func=cmd_identity)

    info = subparsers.add_parser("info", help="Print the environment's provenance block.")
    _add_common(info)
    info.set_defaults(func=cmd_info)

    reward = subparsers.add_parser("reward", help="Reward scale fitting.")
    reward_sub = reward.add_subparsers(dest="reward_command", required=True)
    fit = reward_sub.add_parser("fit", help="Fit the reward scales on the train slice.")
    _add_common(fit)
    fit.add_argument("--write", action="store_true", help="Write reward_fit.yaml into the release.")
    fit.set_defaults(func=cmd_reward_fit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print("interrupted", file=sys.stderr)
        return EXIT_FAIL
    except Exception as exc:  # noqa: BLE001 - the CLI reports, it does not traceback
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAIL


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
