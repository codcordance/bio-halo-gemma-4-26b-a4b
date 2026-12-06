"""Audit Rémy's fresh calibration records without replacing the historical release."""

import argparse
import datetime
import difflib
import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL = "google/gemma-4-26b-a4b-it"
OWNED_SUITES = {"biolab_broad", "molbio_design_v2"}
V6_MUTATION_CHECKS = {
    "remy_v6_paired_splicing": "orientation_sensitivity_passed",
    "remy_v6_hic_audit": "balancing_sensitivity_passed",
}


def load_jsonl(path, parse_errors):
    rows = []
    if not path.exists():
        return rows
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            parse_errors.append({"path": str(path), "line": number})
    return rows


def normalize_question(question):
    return " ".join(re.findall(r"[a-z0-9]+", question.lower()))


def has_near_overlap(question, references):
    for reference in references:
        if question in reference or reference in question:
            return True
        if 2 * min(len(question), len(reference)) / (len(question) + len(reference)) < 0.88:
            continue
        matcher = difflib.SequenceMatcher(None, question, reference, autojunk=False)
        if matcher.quick_ratio() >= 0.88 and matcher.ratio() >= 0.88:
            return True
    return False


def schema_errors(record):
    errors = []
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return ["missing_messages"]
    if not any(message.get("role") == "assistant" for message in messages):
        errors.append("missing_assistant")
    tool_ids = set()
    for message in messages:
        if message.get("role") not in {"system", "user", "assistant", "tool"}:
            errors.append("invalid_role")
        for call in message.get("tool_calls") or []:
            if not isinstance(call.get("function", {}).get("arguments"), dict):
                errors.append("unparsed_tool_arguments")
            if call.get("id"):
                tool_ids.add(call["id"])
        if message.get("role") == "tool" and message.get("tool_call_id") not in tool_ids:
            errors.append("unknown_tool_response")
    return sorted(set(errors))


def reference_accesses(record):
    found = []
    pattern = re.compile(r"/root(?:/|\b)|\b(?:biolab_\w+|bix_skill_gen|molbio_core|molbio_design_modal|_build_task|_evaluate_molbio_design|solve_reference)\b")
    for message in record.get("messages") or []:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") not in {"run_shell", "run_python"}:
                continue
            arguments = function.get("arguments") or {}
            if isinstance(arguments, dict):
                content = str(arguments.get("command") or arguments.get("code") or "")
                matches = sorted(set(pattern.findall(content)))
                if matches:
                    found.append({"rollout_idx": record.get("rollout_idx"), "matched_references": matches})
    return found


def gpu_runtime(ledger_path, timestamp):
    errors = []
    rows = load_jsonl(ledger_path, errors)
    latest = {}
    for row in rows:
        if row.get("event") == "h200_container_runtime":
            latest[row.get("container_id")] = row
    now = datetime.datetime.fromisoformat(timestamp)
    total = Decimal(0)
    active = []
    for container_id, row in latest.items():
        try:
            start = datetime.datetime.fromisoformat(row["started_at_utc"])
            if row.get("stopped_at_utc") is None:
                seconds = Decimal(str(max(0, (now - start).total_seconds())))
                active.append(container_id)
            else:
                stop = datetime.datetime.fromisoformat(row["stopped_at_utc"])
                seconds = max(Decimal(str(row["seconds"])), Decimal(str((stop - start).total_seconds())))
                if seconds < 0:
                    raise ValueError("negative_runtime")
            total += seconds
        except (KeyError, TypeError, ValueError):
            errors.append({"container_id": container_id, "error": "invalid_h200_runtime_event"})
    return {"container_seconds": str(total) if not errors else None,
            "estimated_usd": str(total * Decimal("4.54") / Decimal(3600)) if not errors else None,
            "active_container_ids": active, "ledger_errors": errors,
            "container_count": len(latest)}


def get_balance(timestamp, ledger_path):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        for line in (Path.home() / ".env.bixbench").read_text().splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip().removeprefix("export ") == "OPENROUTER_API_KEY":
                values = shlex.split(value, comments=True)
                key = values[0] if values else None
    if not key:
        return {"verified": False, "error": "missing_key"}
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/auth/key",
        headers={"Authorization": "Bearer " + key},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read(), parse_float=Decimal)["data"]
    except (urllib.error.URLError, KeyError, ValueError) as error:
        return {"verified": False, "error_type": type(error).__name__}
    balance = {
        "verified": True,
        "checked_at_utc": timestamp,
        "usage": str(data.get("usage")),
        "limit_remaining": str(data.get("limit_remaining")),
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if not ledger_path.exists():
        initial = {"event": "initial_openrouter_balance", "usage": "0", "limit_remaining": "4.5"}
        ledger_path.write_text(json.dumps(initial) + "\n")
    with ledger_path.open("a") as stream:
        stream.write(json.dumps({"event": "openrouter_balance", **balance}) + "\n")
    balance["spend_since_initial_usd"] = balance["usage"]
    balance["over_initial_credit_usd"] = str(max(Decimal(0), Decimal(balance["usage"]) - Decimal("4.5")))
    balance["initial_credit_exceeded"] = Decimal(balance["usage"]) > Decimal("4.5")
    return balance


def get_containers(timestamp):
    try:
        process = subprocess.run(
            [str(Path.home() / ".local/bin/modal"), "container", "list", "--json"],
            capture_output=True, text=True, timeout=30, check=True,
        )
        containers = json.loads(process.stdout)
        if not isinstance(containers, list):
            raise TypeError("unexpected_container_list")
        return {"verified": True, "count": len(containers), "checked_at_utc": timestamp}
    except (subprocess.SubprocessError, TypeError, ValueError, OSError) as error:
        return {"verified": False, "error_type": type(error).__name__, "checked_at_utc": timestamp}


def serving_batch_evidence(root, directory, batch, sources):
    template = root / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
    local_hash = hashlib.sha256(template.read_bytes()).hexdigest()
    log_path = directory / f"gpu_server_{batch}.startup.log"
    log = log_path.read_text() if log_path.exists() else ""
    checks = {
        "vllm_0_32_0": "version 0.32.0" in log or "engine (v0.32.0)" in log,
        "bfloat16": "dtype=torch.bfloat16" in log,
        "unquantized_weights": "quantization=None" in log,
        "gemma4_tool_parser": "tool_call_parser': 'gemma4'" in log,
        "gemma4_reasoning_parser": "reasoning_parser': 'gemma4'" in log,
        "halo_template_path": "chat_template': '/root/gemma4-reasoning-effort.jinja'" in log,
    }
    direct_path = directory / f"gpu_serving_evidence_{batch}.json"
    direct_evidence = None
    direct_error = None
    if direct_path.exists():
        try:
            direct_evidence = json.loads(direct_path.read_text())
            if not isinstance(direct_evidence, dict):
                raise TypeError("serving evidence must be an object")
        except (json.JSONDecodeError, TypeError):
            direct_evidence = None
            direct_error = "pending_or_malformed_json"
    expected_flags = {
        "--dtype": "bfloat16", "--tool-call-parser": "gemma4",
        "--reasoning-parser": "gemma4", "--chat-template": "/root/gemma4-reasoning-effort.jinja",
        "--moe-backend": "triton", "--served-model-name": MODEL,
    }
    direct_checks = {flag: direct_evidence is not None and direct_evidence.get(flag) == value for flag, value in expected_flags.items()}
    remote_hash_path = directory / f"gpu_template_sha256_{batch}.txt"
    if batch == "b01" and not remote_hash_path.exists():
        remote_hash_path = directory / "gpu_template_sha256.txt"
    hash_text = remote_hash_path.read_text() if remote_hash_path.exists() else ""
    match = re.search(r"\b[0-9a-f]{64}\b", hash_text)
    observed_hashes = {"hash_file": match.group() if match else None,
                       "process_metadata": direct_evidence.get("template_sha256") if direct_evidence else None}
    recorded_hashes = [value for value in observed_hashes.values() if value is not None]
    hash_verified = bool(recorded_hashes) and all(value == local_hash for value in recorded_hashes)
    confirmed = hash_verified and all(checks.values()) and all(direct_checks.values())
    timestamps = re.findall(r"\b\d{2}-\d{2} \d{2}:\d{2}:\d{2}\b", log)
    return {
        "batch": batch, "source_files": sorted(sources),
        "configuration": "vllm/vllm-openai:v0.32.0, bf16, gemma4 tool and reasoning parsers",
        "configured_template_path": str(template), "configured_template_sha256": local_hash,
        "remote_template_sha256": observed_hashes["process_metadata"] or observed_hashes["hash_file"],
        "remote_hash_observations": observed_hashes,
        "remote_template_hash_evidence_path": str(remote_hash_path),
        "direct_serving_evidence_path": str(direct_path), "direct_serving_evidence": direct_evidence,
        "direct_serving_evidence_error": direct_error, "direct_configuration_checks": direct_checks,
        "startup_log_path": str(log_path),
        "startup_log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest() if log_path.exists() else None,
        "first_startup_log_timestamp": timestamps[0] if timestamps else None,
        "startup_log_timestamp_timezone": "UTC deployment context; log timestamps omit the year and timezone",
        "startup_configuration_checks": checks, "startup_matches_configuration": all(checks.values()),
        "runtime_template_hash_verified": hash_verified, "configured_halo_template_confirmed": confirmed,
        "weight_or_logit_parity_verified": False,
    }


def serving_evidence(root, directory, batch_sources):
    batches = {batch: serving_batch_evidence(root, directory, batch, sources) for batch, sources in sorted(batch_sources.items())}
    latest = batches[sorted(batches)[-1]] if batches else {}
    confirmed = bool(batches) and all(batch["configured_halo_template_confirmed"] for batch in batches.values())
    return {
        **latest, "paid_modal_batches": sorted(batches), "per_batch": batches,
        "all_paid_batches_verified": confirmed, "configured_halo_template_confirmed": confirmed,
        "runtime_template_hash_verified": bool(batches) and all(batch["runtime_template_hash_verified"] for batch in batches.values()),
        "weight_or_logit_parity_verified": False,
        "scope": "Each paid batch is matched to its own startup flags, process metadata and remote template hash. Missing or contradictory batch evidence keeps completion unproven. Model weight and logit equivalence were not compared.",
    }


def mutation_evidence(artifacts):
    results = {}
    for family, check in V6_MUTATION_CHECKS.items():
        observations = [
            {"source": artifact["path"], "passed": artifact["result"][family][check]}
            for artifact in artifacts
            if isinstance(artifact["result"].get(family), dict) and check in artifact["result"][family]
        ]
        if observations:
            results[family] = {"check": check, "passed": all(item["passed"] is True for item in observations),
                               "observations": observations}
    return results


def selftest_evidence(artifacts):
    checks = []
    families = set()
    mutations = mutation_evidence(artifacts)
    for artifact in artifacts:
        result = artifact["result"]
        if "all_pass" in result:
            families.add(result.get("family"))
            checks.append(result["all_pass"] is True and result.get("checked", 0) >= 20)
            checks.extend(value is True for key, value in result.items() if key.endswith("_checks_passed"))
        else:
            for family, value in result.items():
                families.add(family)
                checks.append(isinstance(value, dict) and value.get("ok") is True and value.get("n_checked", 0) >= 9)
    for family in V6_MUTATION_CHECKS:
        checks.append(mutations.get(family, {}).get("passed") is True)
    return bool(checks) and all(checks), families


def cpu_check_evidence(path):
    if not path.exists():
        return {"available": False, "passed": False, "path": str(path)}
    result = json.loads(path.read_text())
    codes = {}
    pending = [("", result)]
    while pending:
        prefix, value = pending.pop()
        if isinstance(value, dict):
            for key, child in value.items():
                name = prefix + key
                if (key in {"returncode", "exit_code"} or key.endswith("_exit")) and type(child) is int:
                    codes[name] = child
                pending.append((name + ".", child))
        elif isinstance(value, list):
            pending.extend((prefix + str(index) + ".", child) for index, child in enumerate(value))
    return {"available": True, "passed": bool(codes) and all(code == 0 for code in codes.values()),
            "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "exit_codes": codes, "results": result}


def pipeline_evidence(path, points):
    evidence = cpu_check_evidence(path)
    results = evidence.get("results", {})
    verified = [point for point in points if point["verified"]]
    keys = sorted((point["env_suite"], point["task_id"]) for point in verified)
    key_hash = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    expected = {
        "verified_tasks": len(verified), "verified_task_keys_sha256": key_hash,
        "core_tasks": sum(3 <= point["raw_n_pass"] <= 5 for point in verified),
        "band_tasks": sum(2 <= point["raw_n_pass"] <= 6 for point in verified),
    }
    matches = {key: results.get(key) == value for key, value in expected.items()}
    succeeded = {check.get("script") for check in results.get("checks", []) if check.get("exit_code") == 0}
    required_scripts = {"tally_calibrated_envs.py", "assemble_and_audit_datasets.py"}
    evidence["command_exit_codes_passed"] = evidence["passed"]
    evidence["required_scripts_succeeded"] = required_scripts <= succeeded
    evidence["current_verified_point_summary"] = expected
    evidence["snapshot_matches_current_points"] = matches
    evidence["key_digest_method"] = "SHA256 of compact JSON encoding of sorted (env_suite, task_id) tuples"
    evidence["passed"] = evidence["passed"] and evidence["required_scripts_succeeded"] and all(matches.values())
    return evidence


def final_runner_evidence(root, directory):
    evidence = cpu_check_evidence(directory / "runner_final_checks.json")
    results = evidence.get("results", {})
    sources = {
        "biolab_source_sha256": root / "bio_posttrain/envs/biolab/run_biolab_broad_modal.py",
        "molbio_source_sha256": root / "bio_posttrain/envs/molbio/molbio_design_v2_modal.py",
    }
    matches = {key: results.get(key) == hashlib.sha256(path.read_bytes()).hexdigest() for key, path in sources.items()}
    evidence["tested_source_hash_matches"] = matches
    evidence["passed"] = evidence["passed"] and all(matches.values())
    evidence["log_artifacts"] = [
        {"path": value, "sha256": hashlib.sha256(Path(value).read_bytes()).hexdigest() if Path(value).exists() else None}
        for value in results.get("log_paths", [])
    ]
    return evidence


def runner_selftest_evidence(directory):
    final_path = directory / "biolab_final_selftest_run.txt"
    path = final_path if final_path.exists() else directory / "biolab_v6_selftest_run.txt"
    text = path.read_text() if path.exists() else ""
    matches = re.findall(r"SELFTEST:\s*(\d+)/(\d+) families PASSED all (\d+)", text)
    counts = tuple(map(int, matches[-1])) if matches else None
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
            "families_passed": counts[0] if counts else None,
            "families_checked": counts[1] if counts else None,
            "cases_per_family": counts[2] if counts else None,
            "scope": "Remote runner generation and metadata checks. Generator-specific artifacts record independent solver and mutation checks.",
            "passed": counts is not None and counts[0] == counts[1] and counts[2] >= 9}


def authentication_evidence(directory):
    batches = {}
    for path in sorted(directory.glob("server_auth_evidence_b*.json")):
        match = re.fullmatch(r"server_auth_evidence_(b\d+)\.json", path.name)
        if match is None:
            continue
        entry = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "verified": False}
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            entry["error"] = "pending_or_malformed_json"
            batches[match.group(1)] = entry
            continue
        expected = {"missing_key": 401, "revoked_key": 401, "rotated_key": 200}
        statuses = {case: data.get("results", {}).get(case, {}).get("status") for case in expected}
        entry.update({"at_utc": data.get("at_utc"), "status_codes": statuses,
                      "credential_values_omitted": data.get("credential_values_omitted"),
                      "verified": data.get("verified") is True and data.get("credential_values_omitted") is True and statuses == expected})
        batches[match.group(1)] = entry
    return batches


def calibration_plan_evidence(directory):
    plans = []
    for path in sorted(directory.glob("remy_gpu_b*_plan.json")):
        entry = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "batch": path.stem.removeprefix("remy_gpu_").removesuffix("_plan")}
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            plans.append({**entry, "error": "pending_or_malformed_json"})
            continue
        rows = data.get("tasks") if isinstance(data, dict) else data
        if not isinstance(rows, list) or any(not isinstance(row, dict) or not {"seed", "env_suite", "family"} <= row.keys() for row in rows):
            plans.append({**entry, "error": "invalid_plan_schema"})
            continue
        seeds = [row["seed"] for row in rows]
        plans.append({
            **entry, "plan_status": data.get("status") if isinstance(data, dict) else None,
            "planned_tasks": len(rows), "unique_seeds": len(set(seeds)),
            "minimum_seed": min(seeds) if seeds else None, "maximum_seed": max(seeds) if seeds else None,
            "per_family": dict(Counter(row["env_suite"] + "::" + row["family"] for row in rows)),
            "scope": "Planned entries establish reserved inputs. Actual outcomes come from completed summaries and raw rollouts.",
        })
    return plans


def security_evidence(directory, budget_events):
    safe_fields = {
        "event", "at_utc", "batch", "completed_tasks", "failed_workers", "unresolved_plan_tasks",
        "server_app_stopped", "containers_verified_empty", "old_deployment_stopped",
        "new_secret_in_private_environment_file", "credential_values_omitted", "modal_estimated_usd_after_shutdown",
    }
    events = [{key: value for key, value in event.items() if key in safe_fields}
              for event in budget_events if event.get("event") in {"service_key_rotated", "modal_batch_stopped"}]
    artifacts = {}
    for name in ("server_secret_checks.json", "security_redaction_audit.json", "final_raw_security_checks.json", "credential_scan_final.json", "remy_gpu_b02_shutdown.json"):
        path = directory / name
        entry = {"path": str(path), "available": path.exists()}
        if path.exists():
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError:
                entry["error"] = "pending_or_malformed_json"
                artifacts[name] = entry
                continue
            if name == "server_secret_checks.json":
                allowed = ("credential_absent_from_command_arguments", "empty_fails_closed", "missing_fails_closed")
                entry["exit_code"] = data.get("exit_code")
                entry["checks"] = {key: data.get("checks", {}).get(key) for key in allowed}
                entry["passed"] = data.get("exit_code") == 0 and all(value is True for value in entry["checks"].values())
            elif name == "security_redaction_audit.json":
                entry.update({"at_utc": data.get("at_utc"), "recorded_redaction_entries": len(data.get("revoked_service_key_redactions", [])),
                              "credential_values_omitted": data.get("credential_values_omitted")})
            elif name == "final_raw_security_checks.json":
                entry.update({"configured_secret_match_count": len(data.get("configured_secret_matches", [])),
                              "raw_files_checked": data.get("raw_files_checked"),
                              "symlink_tool_commands_detected": data.get("symlink_tool_commands_detected")})
            elif name == "credential_scan_final.json":
                entry.update({"at_utc": data.get("at_utc"), "configured_credential_count": data.get("configured_credential_count"),
                              "files_checked": data.get("files_checked"), "matched_path_count": len(data.get("matched_paths", [])),
                              "staged_credential_match": data.get("staged_credential_match"),
                              "credential_values_omitted": data.get("credential_values_omitted"),
                              "scope": "Point-in-time persistent-artifact scan. Additional calibration outputs require a new scan."})
            else:
                entry.update({"at_utc": data.get("at_utc"), "containers_at_shutdown": len(data.get("containers", [])),
                              "deployment_states": [{key: server.get(key) for key in ("app_id", "state", "stopped_at")} for server in data.get("server", [])]})
        artifacts[name] = entry
    plan_path = directory / "remy_gpu_b02_plan.json"
    reserved = None
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        seeds = [row["seed"] for row in plan]
        reserved = {"batch": "b02", "source": str(plan_path), "plan_entries": len(plan),
                    "minimum_seed": min(seeds), "maximum_seed": max(seeds),
                    "scope": "The plan reserves every listed seed. Unresolved entries retain unknown cancelled or unsubmitted status."}
    return {"events": events, "artifacts": artifacts, "reserved_b02_plan": reserved,
            "runtime_authentication": authentication_evidence(directory),
            "rotation_provenance": "B02 was stopped after a service credential literal appeared in source-inspection output. That credential was revoked and replaced.",
            "replacement_authentication": "The server receives VLLM_API_KEY through a Modal Secret populated from the private environment. Missing or empty credentials fail closed in the server checks.",
            "vllm_authentication_source": "https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/entrypoints/serve/middleware/register.py",
            "credential_values_omitted": True}


def multiplex_hardening_evidence(root, directory, selftests, points):
    path = directory / "remy_b03_pilot_diagnostics.json"
    pilot = json.loads(path.read_text()) if path.exists() else {}
    groups = [row for row in pilot.get("groups", []) if row.get("family") == "pcr_primer_design_remy_v4"]
    histogram = Counter()
    for group in groups:
        histogram.update(group.get("histogram", {}))
    artifact = next(
        (
            item
            for item in selftests
            if item["result"].get("family") == "multiplex_pcr_remy_v5"
            and item["path"].endswith("/molbio_v5_selftest.json")
        ),
        None,
    ) or next((item for item in selftests if item["result"].get("family") == "multiplex_pcr_remy_v5"), None)
    source = root / "bio_posttrain/envs/molbio/molbio_remy_v5.py"
    final_log = directory / "molbio_v5_selftest_final.txt"
    final_text = final_log.read_text() if final_log.exists() else ""
    runner = root / "bio_posttrain/envs/molbio/molbio_design_v2_modal.py"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None
    runner_hash = hashlib.sha256(runner.read_bytes()).hexdigest() if runner.exists() else None
    result = artifact["result"] if artifact else {}
    source_matches = result.get("source_sha256") is not None and result["source_sha256"] == source_hash
    runner_matches = result.get("runner_sha256") is not None and result["runner_sha256"] == runner_hash
    canonical_confirmed = source_matches and runner_matches and result.get("all_pass") is True and result.get("tool_contract_checks_passed") is True and "App completed" in final_text
    return {
        "family": "multiplex_pcr_remy_v5", "classification": "Multiplex PCR difficulty hardening",
        "source_family": "pcr_primer_design_remy_v4", "source_family_classification": "PCR prompt-contract fix",
        "features": ["Individual core PCR gates", "Two nonoverlapping amplicons",
                     "Global four-primer rounded Tm spread", "Bidirectional cross-amplicon 3-prime suffix constraints"],
        "source_pilot": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
                         "at_utc": pilot.get("at_utc"), "groups": groups,
                         "completed_tasks": sum(group.get("completed", 0) for group in groups),
                         "histogram_n_pass_of_8": dict(histogram),
                         "high_success_observed": bool(histogram) and all(key in {"7", "8"} for key, count in histogram.items() if count),
                         "scope": "Small early pilot snapshot at the observed difficulties. Every observed score is retained. Population success rates are unmeasured."},
        "selftest_artifact": artifact,
        "canonical_selftest_log": {"path": str(final_log), "sha256": hashlib.sha256(final_log.read_bytes()).hexdigest() if final_log.exists() else None,
                                   "app_completed": "App completed" in final_text},
        "current_source_sha256": source_hash, "current_runner_sha256": runner_hash,
        "tested_source_matches_current": source_matches, "tested_runner_matches_current": runner_matches,
        "canonical_selftest_confirmed": canonical_confirmed,
        "paid_verified_tasks": sum(point.get("family") == "multiplex_pcr_remy_v5" and point["verified"] for point in points),
    }


def point_counts(points, field):
    groups = defaultdict(Counter)
    for point in points:
        counts = groups[point.get(field, "unknown")]
        counts["attempted"] += 1
        counts["verified"] += int(point["verified"])
        counts["core_3_to_5"] += int(point["verified"] and 3 <= point["raw_n_pass"] <= 5)
        counts["band_2_to_6"] += int(point["verified"] and 2 <= point["raw_n_pass"] <= 6)
    return groups


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bixbench", type=Path, default=Path("/tmp/bixbench.jsonl"))
    parser.add_argument("--budget-ledger", type=Path, default=Path.home() / "bio_calib_runs/remy/budget.jsonl")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    reports = root / "bio_posttrain/reports"
    baseline = json.loads((reports / "remy_calib_baseline.json").read_text())
    timestamp = datetime.datetime.now(datetime.UTC).isoformat()
    first_phase_path = args.budget_ledger.parent / "remy_expansion_phase1_snapshot.json"
    first_phase = json.loads(first_phase_path.read_text()) if first_phase_path.exists() else None
    parse_errors = []
    previous = load_jsonl(reports / "CALIBRATED_25_75_ENVS.jsonl", parse_errors)
    baseline_ids = {row["task_id"] for row in previous}
    known_seeds = set(baseline["known_biolab_bix_molbio_seeds"])
    source_hash_matches = {
        filename: hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest
        for filename, digest in baseline["source_sha256"].items()
    }
    paths = []
    summaries = defaultdict(list)
    trajectories = defaultdict(list)
    cost_rows = []
    for suite in ("biolab", "molbio"):
        directory = root / "bio_posttrain/envs" / suite / "runs"
        for path in sorted(directory.glob("*remy_expansion*_summary.jsonl")):
            paths.append(path)
            rows = load_jsonl(path, parse_errors)
            cost_rows.extend(rows)
            for row in rows:
                row["_source_file"] = str(path)
                summaries[(row.get("env_suite"), row.get("task_id"))].append(row)
        for path in sorted(directory.glob("*remy_expansion*_trajectories.jsonl")):
            paths.append(path)
            for row in load_jsonl(path, parse_errors):
                trajectories[(row.get("env_suite"), row.get("task_id"))].append(row)
    reference_rows = load_jsonl(args.bixbench, parse_errors)
    reference_questions = [normalize_question(row["question"]) for row in reference_rows if row.get("question")]
    points = []
    family_new = defaultdict(Counter)
    overlap_exact = []
    overlap_near = []
    winning_schema_errors = []
    missing_questions = []
    reference_access_violations = []
    for key in sorted(set(summaries) | set(trajectories), key=str):
        rows = summaries[key]
        raw = trajectories[key]
        summary = rows[0] if rows else {}
        errors = []
        if len(rows) != 1:
            errors.append("duplicate_or_missing_summary")
        if len(raw) != 8 or sorted(row.get("rollout_idx", -1) for row in raw) != list(range(8)):
            errors.append("missing_or_duplicate_rollouts")
        if summary.get("n_rollouts") != 8:
            errors.append("summary_rollout_count")
        if key[0] not in OWNED_SUITES:
            errors.append("unowned_suite")
        if any((row.get("model") or "").lower() != MODEL for row in raw):
            errors.append("model_mismatch")
        if any(row.get("error") or row.get("finish_reason") == "error" for row in raw):
            errors.append("rollout_error")
        if any(row.get("grade") not in (0, 1) for row in raw):
            errors.append("invalid_grade")
        passes = sum(row.get("grade", 0) for row in raw if row.get("grade") in (0, 1))
        if passes != summary.get("n_pass"):
            errors.append("pass_count_mismatch")
        seed = summary.get("seed")
        if not isinstance(seed, int) or not 5000 <= seed < 30000:
            errors.append("seed_outside_lane")
        if seed in known_seeds or key[1] in baseline_ids:
            errors.append("baseline_overlap")
        for field in ("seed", "family", "difficulty"):
            if any(row.get(field) != summary.get(field) for row in raw):
                errors.append("raw_summary_" + field + "_mismatch")
        question = summary.get("question")
        if not question and raw:
            question = next((message.get("content") for message in raw[0].get("messages", []) if message.get("role") == "user"), "")
        normalized = normalize_question(question or "")
        if not normalized:
            missing_questions.append(key[1])
        elif normalized in reference_questions:
            overlap_exact.append(key[1])
        elif has_near_overlap(normalized, reference_questions):
            overlap_near.append(key[1])
        for row in raw:
            if row.get("grade") == 1:
                found = schema_errors(row)
                if found:
                    winning_schema_errors.append({"task_id": key[1], "rollout_idx": row.get("rollout_idx"), "errors": found})
        accesses = [match for row in raw for match in reference_accesses(row)]
        if accesses:
            errors.append("reference_solver_or_root_access")
            reference_access_violations.append({"task_id": key[1], "accesses": accesses})
        providers = {"openrouter" if row.get("provider") == "openrouter" else "modal" if ".modal.run" in str(row.get("provider", "")) else "unknown" for row in raw}
        provider = next(iter(providers)) if len(providers) == 1 else "unknown"
        if len(providers) > 1:
            errors.append("mixed_provider_rollouts")
        verified = not errors
        family = key[0] + "::" + str(summary.get("family")) if key[0] else "unknown"
        family_new[family]["attempted"] += 1
        family_new[family]["verified"] += int(verified)
        family_new[family]["core"] += int(verified and 3 <= passes <= 5)
        family_new[family]["band"] += int(verified and 2 <= passes <= 6)
        points.append({
            "env_suite": key[0], "task_id": key[1], "family": summary.get("family"), "family_key": family,
            "difficulty": summary.get("difficulty"), "seed": seed,
            "reported_n_pass": summary.get("n_pass"), "raw_n_pass": passes,
            "raw_n_rollouts": len(raw), "provider": provider, "verified": verified, "errors": sorted(set(errors)),
            "summary_sources": [row["_source_file"] for row in rows],
        })
    generation_failures = [row for row in load_jsonl(args.budget_ledger, parse_errors) if row.get("event") == "generation_failure"]
    present_task_ids = {point["task_id"] for point in points}
    for failure in generation_failures:
        if failure["task_id"] in present_task_ids:
            continue
        points.append({**failure, "family_key": failure["env_suite"] + "::" + failure["family"], "verified": False, "raw_n_rollouts": 0,
                       "raw_n_pass": 0, "reported_n_pass": None,
                       "errors": ["generation_failure", failure.get("error_type", "unknown_error")]})
        family_new[failure["env_suite"] + "::" + failure["family"]]["attempted"] += 1
    families = []
    for family in sorted(set(baseline["family_band_counts"]) | set(family_new)):
        before = baseline["family_band_counts"].get(family, {})
        new = family_new[family]
        families.append({
            "family": family, "core_before": before.get("core_3_to_5", 0),
            "core_new": new["core"], "core_after": before.get("core_3_to_5", 0) + new["core"],
            "band_before": before.get("band_2_to_6", 0), "band_new": new["band"],
            "band_after": before.get("band_2_to_6", 0) + new["band"],
            "new_attempted": new["attempted"], "new_verified": new["verified"],
        })
    export_directory = args.budget_ledger.parent
    export_directory.mkdir(parents=True, exist_ok=True)
    exported_manifests = {}
    export_specs = (
        ("band_25_75", 2, 6, None), ("core_3_5", 3, 5, None),
        ("halo_template_band_25_75", 2, 6, "modal"), ("halo_template_core_3_5", 3, 5, "modal"),
    )
    for name, minimum, maximum, provider in export_specs:
        export_path = export_directory / f"remy_expansion_{name}_envs.jsonl"
        exported_count = 0
        with export_path.open("w") as stream:
            for point in points:
                if not point["verified"] or not minimum <= point["raw_n_pass"] <= maximum:
                    continue
                if provider is not None and point["provider"] != provider:
                    continue
                key = (point["env_suite"], point["task_id"])
                record = dict(summaries[key][0])
                messages = trajectories[key][0].get("messages") or []
                record["system_prompt"] = next((message.get("content", "") for message in messages if message.get("role") == "system"), "")
                record["user_prompt"] = next((message.get("content", "") for message in messages if message.get("role") == "user"), "")
                record["model"] = MODEL
                record["reasoning_effort"] = "low"
                record["calibration_provider"] = point["provider"]
                stream.write(json.dumps(record) + "\n")
                exported_count += 1
        paths.append(export_path)
        exported_manifests[name] = {"path": str(export_path), "tasks": exported_count}
    core = sum(row["core_new"] for row in families)
    band = sum(row["band_new"] for row in families)
    timestamp = datetime.datetime.now(datetime.UTC).isoformat()
    balance = get_balance(timestamp, args.budget_ledger)
    containers = get_containers(timestamp)
    cpu_cost = sum(Decimal(str(row.get("est_modal_usd", 0))) for row in cost_rows)
    gpu = gpu_runtime(args.budget_ledger, timestamp)
    container_state_path = args.budget_ledger.parent / "modal_containers.json"
    container_state = json.loads(container_state_path.read_text()) if container_state_path.exists() else {}
    observed_cost = container_state.get("estimated_usd")
    summary_cost = cpu_cost + Decimal(gpu["estimated_usd"]) if gpu["estimated_usd"] is not None else None
    modal_cost = max(summary_cost, Decimal(str(observed_cost))) if observed_cost is not None and summary_cost is not None else summary_cost
    artifacts = [{"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in paths]
    selftest_paths = sorted(args.budget_ledger.parent.glob("*selftest*.json"))
    selftests = [{"path": str(path), "result": json.loads(path.read_text())} for path in selftest_paths]
    selftests_ok, hardened_names = selftest_evidence(selftests)
    hardened_names.discard("pcr_primer_design_remy_v4")
    per_provider = point_counts(points, "provider")
    for provider in ("openrouter", "modal"):
        per_provider[provider].update({"attempted": 0, "verified": 0, "core_3_to_5": 0, "band_2_to_6": 0})
    first_phase_keys = {(point["env_suite"], point["task_id"]) for point in first_phase["report"]["all_new_points"]} if first_phase else set()
    for point in points:
        point["calibration_phase"] = "unclassified"
        if first_phase:
            key = (point["env_suite"], point["task_id"])
            point["calibration_phase"] = "initial" if key in first_phase_keys else "continuation"
    continuation_points = [point for point in points if point["calibration_phase"] == "continuation"]
    continuation_provider_counts = point_counts(continuation_points, "provider")
    continuation_family_counts = point_counts(continuation_points, "family_key")
    modal_family_counts = point_counts([point for point in points if point.get("provider") == "modal"], "family_key")
    modal_families = []
    for row in families:
        modal_new = modal_family_counts[row["family"]]
        modal_families.append({
            "family": row["family"], "core_before": row["core_before"], "core_new": modal_new["core_3_to_5"],
            "core_after": row["core_before"] + modal_new["core_3_to_5"],
            "band_before": row["band_before"], "band_new": modal_new["band_2_to_6"],
            "band_after": row["band_before"] + modal_new["band_2_to_6"],
            "new_attempted": modal_new["attempted"], "new_verified": modal_new["verified"],
        })
    hardened_counts = [row for row in families if row["family"].split("::")[-1] in hardened_names]
    represented_hardened_names = {row["family"].split("::")[-1] for row in hardened_counts}
    for family in sorted(hardened_names - represented_hardened_names):
        hardened_counts.append({"family": family, "new_attempted": 0, "new_verified": 0,
                                "core_before": 0, "core_new": 0, "core_after": 0,
                                "band_before": 0, "band_new": 0, "band_after": 0})
    no_critical_audit_errors = not any((parse_errors, winning_schema_errors, overlap_exact, overlap_near,
                                      missing_questions, reference_access_violations, gpu["ledger_errors"])) and bool(reference_questions) and all(source_hash_matches.values())
    budget_events = load_jsonl(args.budget_ledger, parse_errors)
    authorizations = [event for event in budget_events if event.get("event") == "modal_budget_authorized"]
    authorization = authorizations[-1] if authorizations else None
    modal_cap = Decimal(authorization["hard_cap_usd"]) if authorization else Decimal(50)
    modal_stop = Decimal(authorization["stop_threshold_usd"]) if authorization else Decimal(45)
    if not Decimal(0) < modal_stop <= modal_cap <= 50:
        raise ValueError("Invalid cumulative Modal budget authorization")
    latest_authorization_index = max((index for index, event in enumerate(budget_events) if event.get("event") == "modal_budget_authorized"), default=-1)
    continuation_ongoing = authorization is not None and not any(
        event.get("event") == "modal_expansion_complete" for event in budget_events[latest_authorization_index + 1:]
    )
    openrouter_exception_accepted = any(
        event.get("event") == "openrouter_budget_exception_accepted"
        for event in budget_events
    )
    openrouter_budget_met = balance.get("verified") is True and Decimal(balance["usage"]) <= Decimal("4.5")
    batch_sources = defaultdict(list)
    unmapped_modal_sources = []
    for point in points:
        if point.get("provider") != "modal":
            continue
        if not point.get("summary_sources"):
            unmapped_modal_sources.append("task_without_summary_source:" + point["task_id"])
        for source in point.get("summary_sources", []):
            match = re.search(r"remy_expansion_gpu_(b\d+)_", Path(source).name)
            if match:
                if source not in batch_sources[match.group(1)]:
                    batch_sources[match.group(1)].append(source)
            else:
                unmapped_modal_sources.append(source)
    serving = serving_evidence(root, args.budget_ledger.parent, batch_sources)
    pipeline_checks = pipeline_evidence(args.budget_ledger.parent / "final_pipeline_checks.json", points)
    completion_checks = {
        "band_target_met": band >= 150, "core_target_met": core >= 100,
        "hardened_selftests_passed": selftests_ok,
        "containers_verified_empty": containers.get("verified") is True and containers.get("count") == 0,
        "modal_estimate_within_cap": modal_cost is not None and modal_cost <= modal_cap,
        "no_critical_audit_errors": no_critical_audit_errors,
        "openrouter_budget_met_or_exception_accepted": openrouter_budget_met or openrouter_exception_accepted,
        "all_paid_modal_batches_verified": serving["all_paid_batches_verified"] and not unmapped_modal_sources,
        "pipeline_matches_current_verified_points": pipeline_checks["passed"],
    }
    status = "continuation_ongoing" if continuation_ongoing else "achieved" if all(completion_checks.values()) else "incomplete"
    cpu_checks = cpu_check_evidence(args.budget_ledger.parent / "halo_cpu_checks.json")
    baseline_controls = [
        cpu_check_evidence(args.budget_ledger.parent / name)
        for name in ("baseline_convention_control.json", "baseline_stall_passive_control.json")
    ]
    final_lint_checks = cpu_check_evidence(args.budget_ledger.parent / "halo_final_lint_checks.json")
    continuation_lint_checks = cpu_check_evidence(args.budget_ledger.parent / "halo_continuation_lint_checks.json")
    v4_lint_checks = cpu_check_evidence(args.budget_ledger.parent / "halo_v4_lint_checks.json")
    v5_lint_checks = cpu_check_evidence(args.budget_ledger.parent / "halo_v5_lint_checks.json")
    final_runner_checks = final_runner_evidence(root, args.budget_ledger.parent)
    changed_line_lint = cpu_check_evidence(args.budget_ledger.parent / "runner_changed_line_lint.json")
    security = security_evidence(args.budget_ledger.parent, budget_events)
    operational_events = []
    for kind in ("cancelled", "failures"):
        for path in sorted(args.budget_ledger.parent.glob(f"*.{kind}.jsonl")):
            for event in load_jsonl(path, parse_errors):
                operational_events.append({"event": kind, "source": str(path), **event})
    runner_selftest = runner_selftest_evidence(args.budget_ledger.parent)
    multiplex_hardening = multiplex_hardening_evidence(root, args.budget_ledger.parent, selftests, points)
    v6_mutation_checks = mutation_evidence(selftests)
    process_timings = [
        {"source": str(path), **json.loads(path.read_text())}
        for path in sorted(args.budget_ledger.parent.glob("gpu_container_process_timing*.json"))
        if path.stat().st_size
    ]
    report = {
        "updated_at_utc": timestamp, "status": status, "model": MODEL, "reasoning_effort": "low",
        "new_attempted_tasks": len(points), "new_verified_tasks": sum(point["verified"] for point in points),
        "new_core_3_to_5": core, "new_band_2_to_6": band,
        "targets": {"scope": "initial_phase", "new_band_minimum": 150, "new_band_upper_target": 200, "new_core_minimum": 100},
        "per_family": families, "all_new_points": points, "per_provider": dict(per_provider),
        "primary_halo_template_per_family": modal_families,
        "primary_halo_template_family_baseline_provenance": "Before counts come from historical manifests whose provider-template parity is unverified. New counts contain valid Modal calibrations. After counts add historical before counts and verified Modal new counts.",
        "v6_mutation_checks": v6_mutation_checks, "remote_biolab_runner_selftest": runner_selftest,
        "hardening_provenance": {
            "multiplex_pcr_v5": multiplex_hardening,
            "v6": {"classification": "Harder derivatives with new analysis features", "measured_source_baseline": None,
                   "empirically_too_easy_source_demonstrated": False,
                   "remy_v6_paired_splicing": ["Verified library labels and export orientation", "Technical-replicate pooling and paired-donor QC", "Exact sign-flip testing with multiple-testing correction"],
                   "remy_v6_hic_audit": ["Sparse-map replicate pooling and bin QC", "Balanced contacts with genomic-distance expected values", "Case-control normalized insulation and deterministic boundary selection"]},
            "molbio": {"reviewed_families": ["pcr_primer_design", "amp_peptide_design", "crispr_grna_hdr_design"],
                       "measured_too_easy_baseline": False, "baseline_scope": "Original PCR, AMP and CRISPR family review",
                       "version4_generator_created": True,
                       "version4_family": "pcr_primer_design_remy_v4", "version4_classification": "PCR prompt-contract fix",
                       "version4_scope": "Documents the existing sequence and physical verifier gates in the task protocol and preserves the underlying verifier. Independent construction, boundary and actual-tool contract checks establish feasibility.",
                       "version4_selftest_artifact": str(args.budget_ledger.parent / "molbio_v4_selftest.json"),
                       "reason": "Existing calibration rates support scaling established difficulty cells. V4 fixes the PCR task/verifier contract."}},
        "hardened_family_counts": hardened_counts,
        "contract_fix_family_counts": [row for row in families if row["family"].endswith("::pcr_primer_design_remy_v4")],
        "completion_checks": completion_checks,
        "original_numerical_targets_met": per_provider["modal"]["band_2_to_6"] >= 150 and per_provider["modal"]["core_3_to_5"] >= 100,
        "first_phase_snapshot": {"path": str(first_phase_path), "source_report_sha256": first_phase["source_report_sha256"],
                                 "modal": first_phase["report"]["per_provider"]["modal"],
                                 "prior_modal_estimated_usd": first_phase["report"]["modal"]["estimated_total_usd"]} if first_phase else None,
        "continuation": {"ongoing": continuation_ongoing,
                         "goal": "Expand the qualified pool until the safe cumulative Modal spending threshold ends calibration",
                         "stop_threshold_usd": str(modal_stop), "cumulative_cap_usd": str(modal_cap),
                         "attempted": len(continuation_points),
                         "verified": sum(point["verified"] for point in continuation_points),
                         "core_3_to_5": sum(counts["core_3_to_5"] for counts in continuation_provider_counts.values()),
                         "band_2_to_6": sum(counts["band_2_to_6"] for counts in continuation_provider_counts.values()),
                         "per_provider": dict(continuation_provider_counts), "per_family": dict(continuation_family_counts)},
        "operational_task_events": operational_events,
        "calibration_plans": calibration_plan_evidence(args.budget_ledger.parent),
        "gpu_container_process_timings": process_timings,
        "modal_only_targets_met": per_provider["modal"]["band_2_to_6"] >= 150 and per_provider["modal"]["core_3_to_5"] >= 100,
        "primary_halo_template_expansion": dict(per_provider["modal"]),
        "local_halo_cpu_checks": cpu_checks,
        "baseline_convention_controls": baseline_controls,
        "final_lint_checks": final_lint_checks, "continuation_lint_checks": continuation_lint_checks,
        "v4_lint_checks": v4_lint_checks, "v5_lint_checks": v5_lint_checks,
        "runner_final_checks": final_runner_checks, "runner_changed_line_lint": changed_line_lint,
        "security": security,
        "calibration_pipeline_checks": pipeline_checks,
        "coding_agent": "Codex gpt-6.1-sol",
        "huggingface_dataset": "hackhalogemmabio/halo-ft-gemma-bio-datasets",
        "huggingface_run_prefix": "runs/remy/remy_calib_expansion/",
        "baseline_source_hash_matches": source_hash_matches,
        "openrouter": {**balance, "budget_exception_accepted": openrouter_exception_accepted},
        "modal": {"estimated_cpu_worker_usd": str(cpu_cost), "recorded_h200_container_seconds": gpu["container_seconds"],
                  "estimated_gpu_usd": gpu["estimated_usd"], "estimated_total_usd": str(modal_cost) if modal_cost is not None else None,
                  "gpu_runtime": gpu, "container_watcher": container_state,
                  "estimate_scope": "Maximum of completed-task CPU plus recorded H200 costs, and the watched-container estimate. These overlapping estimates are not additive. Unobserved containers and unmatched startup or idle costs remain unmeasured.",
                  "hard_cap_usd": str(modal_cap), "stop_threshold_usd": str(modal_stop), "containers": containers,
                  "authorization": authorization, "budget_scope": "Cumulative lane spend including the first phase",
                  "remaining_estimated_usd": str(modal_cap - modal_cost) if modal_cost is not None else None},
        "audits": {"generation_failures": generation_failures,
                   "independent_sampling": {"verified": False, "detail": "Eight distinct rollout indices are required. Provider sampling independence and request-level random seeds were not recorded."},
                   "reference_access_violations": reference_access_violations, "unmapped_modal_sources": unmapped_modal_sources,
                   "jsonl_parse_errors": parse_errors, "winning_schema_errors": winning_schema_errors,
                   "bixbench_reference_questions": len(reference_questions), "bixbench_exact_overlap_task_ids": overlap_exact,
                   "bixbench_near_overlap_task_ids": overlap_near, "missing_question_task_ids": missing_questions,
                   "near_overlap_method": "Lowercase alphanumeric normalization, substring comparison, and SequenceMatcher ratio >= 0.88. This heuristic does not certify semantic disjointness.",
                   "retroenv_heldout_check": "No fresh RetroGen tasks. Reference test and heldout files were unavailable locally."},
        "template_parity": {"openrouter": "unverified", "modal": serving,
                            "detail": "OpenRouter requests low reasoning effort. Modal uses the mounted Halo template under the recorded serving configuration. Weight and logit parity were not measured."},
        "hardened_selftest_artifacts": selftests, "raw_artifacts_ready_for_upload": artifacts,
        "exported_verified_manifests": exported_manifests,
        "limitations": ["Historical out-of-band seeds are absent from baseline manifests.",
                        "Difficulty calibration describes eight samples for each task and does not establish a population success probability.",
                        "Live batches can produce a temporary summary or trajectory count mismatch.",
                        "Completion also requires hardened generator selftests and full runtime cost accounting."],
    }
    (reports / "remy_calib_expansion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    selftest_status = "passed" if selftests_ok else "await verification"
    cpu_check_status = "await verification"
    if cpu_checks["available"]:
        cpu_check_status = "passed" if cpu_checks["passed"] else "failed"
    runner_selftest_status = (
        f"The remote BioLab runner selftest passed {runner_selftest['families_passed']}/{runner_selftest['families_checked']} families across {runner_selftest['cases_per_family']} cases each."
        if runner_selftest["passed"] else "The remote BioLab runner selftest awaits verification."
    )
    pcr_v4_selftests = [artifact["result"] for artifact in selftests if artifact["result"].get("family") == "pcr_primer_design_remy_v4"]
    pcr_v4_status = "PCR V4 contract checks await verification."
    if pcr_v4_selftests:
        result = pcr_v4_selftests[-1]
        state = "passed" if result.get("all_pass") is True and result.get("tool_contract_checks_passed") is True else "failed"
        pcr_v4_status = f"PCR V4 is a prompt-contract fix preserving the physical verifier. Its {result.get('checked')} construction cases, {result.get('boundary_checks')} boundary groups, and actual-tool contract checks {state}."
    multiplex_pilot_scores = ", ".join(f"{count} tasks at {score}/8" for score, count in sorted(multiplex_hardening["source_pilot"]["histogram_n_pass_of_8"].items()))
    multiplex_selftest_status = "Multiplex V5 canonical selftest awaits verification."
    if multiplex_hardening["canonical_selftest_confirmed"]:
        result = multiplex_hardening["selftest_artifact"]["result"]
        multiplex_selftest_status = f"Multiplex V5 passed its canonical {result['checked']}-case selftest, {result['boundary_checks']} boundary groups, and actual-tool contract checks. Tested generator and runner hashes match the frozen source files."
    modal_template_status = "verified Halo-template" if serving["all_paid_batches_verified"] else "Modal"
    modal_evidence_note = "" if serving["all_paid_batches_verified"] else " Per-batch template evidence remains unproven."
    summary_lines = [
        "# Rémy calibration expansion", "",
        f"The {modal_template_status} expansion contains {per_provider['modal']['band_2_to_6']} new band tasks and {per_provider['modal']['core_3_to_5']} new core tasks from {per_provider['modal']['verified']} valid pass@8 tasks.{modal_evidence_note}", "",
        f"OpenRouter produced {per_provider['openrouter']['band_2_to_6']} additional band tasks and {per_provider['openrouter']['core_3_to_5']} core tasks. Its provider-rendered template parity remains unverified.", "",
        f"The expansion status is {status}. {len(points)} tasks have records, {sum(point['verified'] for point in points)} have eight verified rollouts, {band} are in 2–6/8, and {core} are in 3–5/8.", "",
        f"The initial phase targeted 150–200 new band tasks and at least 100 new core tasks on `{MODEL}` with low reasoning effort. The continuation expands the qualified pool until the cumulative Modal estimate reaches the safe ${modal_stop} shutdown threshold within the ${modal_cap} cap.", "",
        f"The first phase retained {first_phase['report']['per_provider']['modal']['band_2_to_6']} Halo-template band tasks and {first_phase['report']['per_provider']['modal']['core_3_to_5']} core tasks. The continuation has added {sum(counts['band_2_to_6'] for counts in continuation_provider_counts.values())} band tasks and {sum(counts['core_3_to_5'] for counts in continuation_provider_counts.values())} core tasks." if first_phase else "The first-phase snapshot is unavailable.", "",
        "The Modal family table adds valid Modal calibrations to historical counts. Before counts have unverified historical provider-template provenance. After counts include those historical values.", "",
        "| Family | Core before | Modal core new | Core after | Band before | Modal band new | Band after |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in modal_families:
        if row["family"].startswith(("biolab", "bix", "molbio")):
            summary_lines.append("| " + " | ".join(str(row[key]) for key in ("family", "core_before", "core_new", "core_after", "band_before", "band_new", "band_after")) + " |")
    summary_lines.extend([
        "", "The combined-provider table includes valid Modal and OpenRouter additions from the initial phase and continuation.", "",
        "| Family | Core before | Combined core new | Core after | Band before | Combined band new | Band after |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in families:
        if row["family"].startswith(("biolab", "bix", "molbio")):
            summary_lines.append("| " + " | ".join(str(row[key]) for key in ("family", "core_before", "core_new", "core_after", "band_before", "band_new", "band_after")) + " |")
    summary_lines.extend([
        "", f"OpenRouter usage is ${balance.get('usage', 'unavailable')} and remaining credit is ${balance.get('limit_remaining', 'unavailable')}. The initial usage was $0 with $4.50 remaining. Usage beyond the initial credit is ${balance.get('over_initial_credit_usd', 'unavailable')}.",
        "", f"Completed workers account for an estimated ${cpu_cost} of Modal cost. Recorded H200 runtime is {gpu['container_seconds']} container seconds. The combined Modal estimate is ${modal_cost}. The container watcher records observed startup and idle intervals. Containers absent from its observations remain unmeasured.",
        "", f"Modal container verification returned {containers.get('count', 'unavailable')} active containers at {timestamp}.",
        "", f"The BixBench comparison checked {len(reference_questions)} reference questions and found {len(overlap_exact)} exact and {len(overlap_near)} heuristic near matches. The heuristic cannot establish semantic disjointness. Fresh tasks cover BioLab and MolBio. RetroEnv test and heldout references were unavailable locally.",
        "", f"Generator errors total {len(generation_failures)}. Failed generation contributes zero verified tasks. Eight distinct rollout indices are checked, and provider sampling independence remains unverified.",
        "", "OpenRouter template parity remains unverified. Modal startup evidence and the configured Halo template SHA256 appear in the JSON report. Weight and logit parity were not measured.",
        "", "| Provider | Verified | Core 3–5/8 | Band 2–6/8 |",
        "| --- | ---: | ---: | ---: |",
        *[f"| {provider} | {counts['verified']} | {counts['core_3_to_5']} | {counts['band_2_to_6']} |" for provider, counts in sorted(per_provider.items())],
        "", "V6 adds harder derivatives with paired-splicing and comparative Hi-C analysis features. A measured 7/8–8/8 source baseline was unavailable. The reviewed MolBio PCR, AMP, and CRISPR families support further calibration at established difficulties.",
        "", pcr_v4_status,
        "", f"Multiplex PCR V5 hardens the V4 contract-fix task with two nonoverlapping amplicons, shared four-primer Tm spread, and cross-amplicon suffix constraints. Its source pilot contains {multiplex_hardening['source_pilot']['completed_tasks']} early V4 tasks with {multiplex_pilot_scores}. This small pilot leaves population success rates unmeasured. V5 has {multiplex_hardening['paid_verified_tasks']} paid verified tasks.",
        "", multiplex_selftest_status,
        "", runner_selftest_status + " V6 mutation checks and source evidence are recorded in the JSON report.",
        "", "Latest runner selftests, tested source hashes, new-module/server Ruff commands and runner changed-line lint have separate evidence in the JSON report. Whole-file historical runner diagnostics and CPU convention failures are retained with their original scopes.",
        "", "Pipeline completion requires successful tally and assembly commands plus an exact match to the current verified task count, sorted-key digest, core count and band count. The credential scan is a point-in-time artifact and needs a final refresh after calibration outputs close.",
        "", f"Hardened families contribute {sum(row['core_new'] for row in hardened_counts)} new core tasks and {sum(row['band_new'] for row in hardened_counts)} new band tasks. Hardened selftests {selftest_status}. Local Halo CPU checks {cpu_check_status}. The unchanged-checkout control results are retained in the JSON report.",
        "", f"The audit found {len(reference_access_violations)} tasks whose tool calls accessed reference module names or `/root` paths. Those tasks contribute zero verified tasks.",
        "", f"The audit found {len(winning_schema_errors)} winning-trajectory schema errors and {len(parse_errors)} malformed JSONL lines. Invalid or incomplete tasks remain in the JSON report and contribute zero new verified tasks.",
        "", "Raw file paths, sizes, and SHA256 hashes are listed in `remy_calib_expansion_report.json`. Historical reports and manifests retain their original contents.",
    ])
    for batch, proof in security["runtime_authentication"].items():
        if proof["verified"]:
            summary_lines.extend(["", f"Batch {batch.upper()} runtime authentication was verified at {proof['at_utc']}. Requests with missing and revoked credentials returned 401, and the rotated credential returned 200. Credential values are omitted."])
    if security["events"]:
        summary_lines.extend([
            "", "B02 was stopped for credential rotation after a service credential literal appeared in source-inspection output. The old deployment shutdown and zero-container snapshot are retained in the security evidence. Its 126 unresolved plan entries are unknown cancelled or unsubmitted work, and all 288 planned seeds remain reserved.",
            "", "The replacement server uses a Modal Secret to inject its environment credential. Missing or empty credentials fail closed in the recorded checks. The report retains redaction-audit references and omits credential values. [vLLM authentication middleware](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/entrypoints/serve/middleware/register.py)",
        ])
    if balance.get("initial_credit_exceeded"):
        exception_status = "accepted" if openrouter_exception_accepted else "awaiting participant acceptance"
        summary_lines.extend(["", f"The OpenRouter budget exception is {exception_status}."])
    summary_lines.extend([
        "", "The verified Halo-template manifests are ready for upload.", "",
        f"- [Band tasks]({exported_manifests['halo_template_band_25_75']['path']})",
        f"- [Core tasks]({exported_manifests['halo_template_core_3_5']['path']})",
        "", "Raw rollout files are available at these local paths.", "",
        *[f"- [{path.name}]({path})" for path in paths if path.name.endswith("_trajectories.jsonl")],
        "", "The intended dataset destination is `hackhalogemmabio/halo-ft-gemma-bio-datasets` under `runs/remy/remy_calib_expansion/`.",
    ])
    (reports / "remy_calib_expansion_summary.md").write_text("\n".join(summary_lines) + "\n")
    logger.info(json.dumps({"attempted": len(points), "verified": sum(point["verified"] for point in points), "new_core": core, "new_band": band, "openrouter": balance, "modal_containers": containers}))


if __name__ == "__main__":
    main()
