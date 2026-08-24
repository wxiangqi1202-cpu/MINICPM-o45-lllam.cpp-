#!/usr/bin/env python3
"""Run and summarize the official omni RTS benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any


MODES = {"quick": 1, "official": 3, "profile": 1}
VALIDITY_KEYS = ("data_valid", "realtime_eligible", "core_sufficient", "score_eligible")
STAGE_KEYS = ("encode", "llm_prefill", "llm_decode", "tts", "token2wav")
FIXED_ENV = {
    "ASCEND_RT_VISIBLE_DEVICES": "0,1",
    "DEVICE_IDS": "0,1",
    "DEVICE_COUNT": "2",
    "RTS_DEVICE_ID": "0",
    "RTS_DEVICE_IDS": "0",
    "RTS_DEVICE_COUNT": "1",
    "RTS_ASSIGNMENT_MODE": "round_robin",
    "RTS_ROTATION_ROUNDS": "1",
    "RTS_MIN_CORE_FRAMES": "3",
    "RTS_MAX_RETRIES": "0",
    "RTS_SEND_INTERVAL_S": "1",
    "RTS_PAD_BEFORE": "0",
    "RTS_PAD_AFTER": "0",
    "EVAL_SEED": "42",
    "OMNI_SAMPLER_SEED": "42",
    "GGML_CANN_WEIGHT_NZ": "off",
    "GGML_CANN_ACL_GRAPH": "off",
    "GGML_CANN_PREFILL_USE_GRAPH": "on",
    "LLAMA_FA_DECODE_MAX_KV": "512",
}


class BenchmarkError(RuntimeError):
    """Raised when a run cannot produce a valid official metric."""


def require_dict(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BenchmarkError(f"{field} must be an object")
    return value


def require_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise BenchmarkError(f"{field} must be finite")
    return result


def parse_report(report_path: Path) -> dict[str, Any]:
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"cannot read report {report_path}: {exc}") from exc
    root = require_dict(report, "report")
    validity = require_dict(root.get("batch_validity"), "batch_validity")
    failed = [key for key in VALIDITY_KEYS if validity.get(key) is not True]
    if failed:
        raise BenchmarkError(f"batch validity failed: {', '.join(failed)}")
    core_rtf = require_number(root.get("batch_core_rtf"), "batch_core_rtf")
    rtf = require_dict(root.get("rtf"), "rtf")
    full_rtf = require_number(rtf.get("rtf_aggregate"), "rtf.rtf_aggregate")
    core = require_dict(rtf.get("core"), "rtf.core")
    nested_core_rtf = require_number(core.get("rtf_aggregate"), "rtf.core.rtf_aggregate")
    if not math.isclose(core_rtf, nested_core_rtf, rel_tol=0.0, abs_tol=0.00005):
        raise BenchmarkError("batch_core_rtf does not match rtf.core.rtf_aggregate")
    if rtf.get("available") is not True or core.get("available") is not True:
        raise BenchmarkError("full and core RTF must both be available")
    core_frames = root.get("n_core_frames")
    nested_core_frames = core.get("n_frames")
    min_core_frames = root.get("min_core_frames")
    if isinstance(min_core_frames, bool) or not isinstance(min_core_frames, int) or min_core_frames < 1:
        raise BenchmarkError("min_core_frames must be a positive integer")
    if isinstance(core_frames, bool) or not isinstance(core_frames, int) or core_frames < min_core_frames:
        raise BenchmarkError(f"n_core_frames must be an integer >= {min_core_frames}")
    if nested_core_frames != core_frames:
        raise BenchmarkError("n_core_frames does not match rtf.core.n_frames")
    core_audio_ms = require_number(core.get("audio_total_ms"), "rtf.core.audio_total_ms")
    core_compute_ms = require_number(core.get("compute_total_ms"), "rtf.core.compute_total_ms")
    if core_audio_ms <= 0 or core_compute_ms <= 0:
        raise BenchmarkError("core audio and compute totals must be positive")
    computed_core_rtf = core_compute_ms / core_audio_ms
    if not math.isclose(core_rtf, computed_core_rtf, rel_tol=0.0, abs_tol=0.00005):
        raise BenchmarkError("batch_core_rtf does not match core compute/audio totals")
    stage_rtf = require_dict(core.get("stage_rtf"), "rtf.core.stage_rtf")
    stages = {key: require_number(stage_rtf.get(key), f"rtf.core.stage_rtf.{key}") for key in STAGE_KEYS}
    if any(value < 0 for value in stages.values()):
        raise BenchmarkError("core stage RTF values must be non-negative")
    workers = root.get("workers")
    if not isinstance(workers, list) or len(workers) != 1:
        raise BenchmarkError("workers must contain exactly one worker")
    worker = workers[0]
    if not isinstance(worker, dict) or type(worker.get("rc")) is not int or worker["rc"] != 0:
        raise BenchmarkError("worker must finish with integer rc=0")
    if worker.get("worker_id") != 0 or str(worker.get("device_id")) != "0" or worker.get("round") != 1:
        raise BenchmarkError("worker must be worker 0 on device 0 in round 1")
    speak = require_dict(root.get("e2e_speak_recv_to_wav_poll_ms"), "e2e_speak_recv_to_wav_poll_ms")
    if not isinstance(speak.get("n"), int) or isinstance(speak.get("n"), bool) or speak["n"] <= 0:
        raise BenchmarkError("SPEAK to WAV sample count must be positive")
    speak_mean = require_number(speak.get("mean_ms"), "e2e_speak_recv_to_wav_poll_ms.mean_ms")
    if speak_mean < 0:
        raise BenchmarkError("SPEAK to WAV mean must be non-negative")
    return {
        "batch_id": root.get("batch_id"),
        "batch_core_rtf": core_rtf,
        "full_rtf": full_rtf,
        "core_frames": core_frames,
        "core_audio_ms": core_audio_ms,
        "core_compute_ms": core_compute_ms,
        "core_stage_rtf": stages,
        "speak_to_wav_mean_ms": speak_mean,
        "validity": {key: validity[key] for key in VALIDITY_KEYS},
        "workers": workers,
    }


def evaluate_acceptance(values: list[float], baseline_median: float | None) -> dict[str, Any]:
    if not values:
        raise BenchmarkError("no valid RTF values")
    median = statistics.median(values)
    result: dict[str, Any] = {
        "eligible": baseline_median is not None and len(values) >= 3,
        "accepted": None,
        "reason": "baseline summary not provided" if baseline_median is None else "at least 3 runs required",
        "relative_change_pct": None,
        "improvement_pct": None,
    }
    if baseline_median is None:
        return result
    baseline = require_number(baseline_median, "baseline median")
    if baseline <= 0:
        raise BenchmarkError("baseline median must be positive")
    change = (median / baseline - 1.0) * 100.0
    result["relative_change_pct"] = change
    result["improvement_pct"] = -change
    if len(values) < 3:
        return result
    median_pass = median <= baseline * 0.99
    worst_run_pass = max(values) <= baseline * 1.02
    result.update({
        "accepted": median_pass and worst_run_pass,
        "reason": "accepted" if median_pass and worst_run_pass else "threshold not met",
        "median_threshold": baseline * 0.99,
        "worst_run_limit": baseline * 1.02,
        "median_pass": median_pass,
        "worst_run_pass": worst_run_pass,
    })
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_model(path: Path) -> dict[str, Any]:
    if path.is_file():
        return {"path": str(path), "type": "file", "size": path.stat().st_size, "sha256": sha256_file(path)}
    if not path.is_dir():
        raise BenchmarkError(f"model path does not exist: {path}")
    digest = hashlib.sha256()
    count = 0
    size = 0
    for child in sorted((item for item in path.rglob("*") if item.is_file()), key=lambda item: item.relative_to(path).as_posix()):
        relative = child.relative_to(path).as_posix()
        child_hash = sha256_file(child)
        child_size = child.stat().st_size
        digest.update(f"{child_hash}  {relative}\n".encode())
        count += 1
        size += child_size
    return {"path": str(path), "type": "directory", "files": count, "size": size, "sha256": digest.hexdigest()}


def hash_test_cases(case_dir: Path) -> dict[str, Any]:
    if not case_dir.is_dir():
        raise BenchmarkError(f"test case directory does not exist: {case_dir}")
    records = []
    for case in sorted(case_dir.iterdir(), key=lambda item: item.name):
        resolved = case.resolve()
        if not resolved.is_dir():
            raise BenchmarkError(f"test case is not a directory: {case}")
        for path in sorted((item for item in resolved.rglob("*") if item.is_file()), key=lambda item: item.relative_to(resolved).as_posix()):
            records.append({
                "case": case.name,
                "path": path.relative_to(resolved).as_posix(),
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
            })
    canonical = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {"path": str(case_dir), "files": records, "sha256": hashlib.sha256(canonical).hexdigest()}


def verify_locked_manifest(input_hash: dict[str, Any], results_root: Path) -> str | None:
    manifest_path = results_root / "input-manifest" / "test_cases.sha256.json"
    if not manifest_path.exists():
        return None
    try:
        locked = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"cannot read locked input manifest: {exc}") from exc
    if locked.get("files") != input_hash["files"]:
        raise BenchmarkError(f"test cases differ from locked manifest: {manifest_path}")
    return sha256_file(manifest_path)


def load_config(config: Path, suite_root: Path) -> dict[str, str]:
    if not config.is_file():
        raise BenchmarkError(f"config does not exist: {config}")
    env = os.environ.copy()
    env["EVAL_SUITE_ROOT"] = str(suite_root)
    command = 'set -a; source "$1"; env -0'
    process = subprocess.run(
        ["bash", "-c", command, "bash", str(config)],
        cwd=suite_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode != 0:
        detail = process.stderr.decode(errors="replace").strip()
        raise BenchmarkError(f"cannot load config {config}: {detail}")
    loaded = {}
    for entry in process.stdout.decode(errors="surrogateescape").split("\0"):
        if "=" in entry:
            key, value = entry.split("=", 1)
            loaded[key] = value
    return loaded


def write_effective_config(path: Path, base_config: Path, environment: dict[str, str]) -> None:
    lines = [f"source {shlex.quote(str(base_config))}"]
    lines.extend(f"export {key}={shlex.quote(value)}" for key, value in sorted(environment.items()))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o444)


def git_metadata(repository: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        process = subprocess.run(["git", "-C", str(repository), *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if process.returncode != 0:
            raise BenchmarkError(process.stderr.strip() or f"git {' '.join(args)} failed")
        return process.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status), "status": status.splitlines()}


def collect_model_hashes(config: dict[str, str]) -> dict[str, dict[str, Any]]:
    paths = {
        "llm": config.get("RTS_MODEL_LLM") or config.get("MODEL_LLM"),
        "tts": config.get("TTS_MODEL_PATH"),
    }
    missing = [name for name, value in paths.items() if not value]
    if missing:
        raise BenchmarkError(f"model paths missing from config: {', '.join(missing)}")
    return {name: hash_model(Path(value).expanduser().resolve()) for name, value in paths.items() if value}


def find_unique_report(run_dir: Path) -> Path:
    reports = list(run_dir.rglob("batch_pooled_report.json"))
    if len(reports) != 1:
        raise BenchmarkError(f"expected exactly one batch_pooled_report.json in {run_dir}, found {len(reports)}")
    return reports[0]


def load_baseline_median(path: Path | None) -> float | None:
    if path is None:
        return None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"cannot read baseline summary {path}: {exc}") from exc
    candidates = [
        ((summary.get("aggregate") or {}).get("core_rtf") or {}).get("median"),
        summary.get("median"),
        summary.get("batch_core_rtf"),
    ]
    for value in candidates:
        if value is not None:
            return require_number(value, "baseline median")
    raise BenchmarkError(f"baseline median not found in {path}")


def summarize_runs(runs: list[dict[str, Any]], baseline_median: float | None) -> dict[str, Any]:
    values = [run["metrics"]["batch_core_rtf"] for run in runs]
    stages = {
        key: {
            "median": statistics.median(run["metrics"]["core_stage_rtf"][key] for run in runs),
            "min": min(run["metrics"]["core_stage_rtf"][key] for run in runs),
            "max": max(run["metrics"]["core_stage_rtf"][key] for run in runs),
        }
        for key in STAGE_KEYS
    }
    return {
        "core_rtf": {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values},
        "full_rtf": {
            "median": statistics.median(run["metrics"]["full_rtf"] for run in runs),
            "min": min(run["metrics"]["full_rtf"] for run in runs),
            "max": max(run["metrics"]["full_rtf"] for run in runs),
        },
        "core_stage_rtf": stages,
        "acceptance": evaluate_acceptance(values, baseline_median),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="official")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--label", required=True)
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--results-root", type=Path, default=Path("/home/wxq/llama-omni-rtf-results"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def print_table(runs: list[dict[str, Any]], aggregate: dict[str, Any]) -> None:
    print("run  core_rtf  full_rtf  frames  speak_to_wav_ms")
    for run in runs:
        metrics = run["metrics"]
        print(
            f"{run['index']:>3}  {metrics['batch_core_rtf']:>8.4f}  "
            f"{metrics['full_rtf']:>8.4f}  {metrics['core_frames']:>6}  "
            f"{metrics['speak_to_wav_mean_ms']:>15.1f}"
        )
    core = aggregate["core_rtf"]
    print(f"core median={core['median']:.4f} min={core['min']:.4f} max={core['max']:.4f}")
    acceptance = aggregate["acceptance"]
    if acceptance["accepted"] is not None:
        print(
            f"accepted={str(acceptance['accepted']).lower()} "
            f"improvement={acceptance['improvement_pct']:.2f}% "
            f"reason={acceptance['reason']}"
        )


def run_benchmark(args: argparse.Namespace) -> Path | None:
    script_path = Path(__file__).resolve()
    source_root = script_path.parents[3]
    repository = source_root if (source_root / ".git").exists() else source_root.parent
    suite_root = source_root / "evaluation"
    run_script = suite_root / "run_eval.sh"
    if not run_script.is_file():
        raise BenchmarkError(f"official evaluation entry does not exist: {run_script}")
    if not args.label or Path(args.label).name != args.label or args.label in {".", ".."}:
        raise BenchmarkError("label must be one non-empty path component")
    runs_count = MODES[args.mode] if args.runs is None else args.runs
    if runs_count <= 0:
        raise BenchmarkError("runs must be positive")
    config_path = args.config.expanduser().resolve()
    results_root = args.results_root.expanduser().resolve()
    config = load_config(config_path, suite_root)
    case_dir = Path(config.get("RTS_TEST_CASE_DIR") or source_root / "runtime-910b2" / "test_cases").expanduser().resolve()
    metadata = git_metadata(repository)
    output_dir = results_root / metadata["commit"] / args.label
    summary_path = output_dir / "summary.json"
    if output_dir.exists():
        raise BenchmarkError(f"result label already exists: {output_dir}")

    baseline_path = args.baseline_summary.expanduser().resolve() if args.baseline_summary else None
    baseline_median = load_baseline_median(baseline_path)
    input_hash = hash_test_cases(case_dir)
    locked_manifest_hash = verify_locked_manifest(input_hash, results_root)
    model_hashes = collect_model_hashes(config)
    environment = dict(FIXED_ENV)
    environment["RTS_TEST_CASE_DIR"] = str(case_dir)
    environment["GGML_CANN_PROFILE"] = "verbose" if args.mode == "profile" else "off"
    environment["OMNI_T2W_PROFILE"] = "2" if args.mode == "profile" else "0"
    effective_config_path = output_dir / "effective-config.env"
    commands = []
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for index in range(1, runs_count + 1):
        run_dir = output_dir / "runs" / f"{timestamp}_{index:02d}"
        commands.append([str(run_script), "rts", "--run-dir", str(run_dir), "--keep-going"])

    if args.dry_run:
        print(f"output: {summary_path}")
        print(f"effective_config: {effective_config_path}")
        for key in sorted(environment):
            print(f"{key}={environment[key]}")
        for command in commands:
            print("command:", " ".join(command))
        return None

    output_dir.mkdir(parents=True, exist_ok=False)
    write_effective_config(effective_config_path, config_path, environment)
    run_results = []
    process_env = os.environ.copy()
    process_env.update(environment)
    process_env["EVAL_CONFIG"] = str(effective_config_path)
    for index, command in enumerate(commands, start=1):
        started_at = datetime.now(timezone.utc)
        started = time.monotonic()
        process = subprocess.run(command, cwd=source_root, env=process_env, check=False)
        elapsed = time.monotonic() - started
        if process.returncode != 0:
            raise BenchmarkError(f"benchmark run {index} failed with rc={process.returncode}: {command[-2]}")
        run_dir = Path(command[-2])
        report_path = find_unique_report(run_dir)
        metrics = parse_report(report_path)
        run_results.append({
            "index": index,
            "started_at": started_at.isoformat(),
            "elapsed_s": elapsed,
            "command": command,
            "run_dir": str(run_dir),
            "report_path": str(report_path),
            "report_sha256": sha256_file(report_path),
            "metrics": metrics,
        })

    aggregate = summarize_runs(run_results, baseline_median)
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "label": args.label,
        "requested_runs": runs_count,
        "repository": metadata,
        "config": {"source": str(config_path), "effective": str(effective_config_path)},
        "results_root": str(results_root),
        "devices": {"physical": [0, 1], "worker": 0, "topology": "CANN0=VPM/APM/T2W,CANN1=LLM/TTS"},
        "environment": environment,
        "models": model_hashes,
        "inputs": {
            "path": input_hash["path"],
            "file_count": len(input_hash["files"]),
            "sha256": input_hash["sha256"],
            "locked_manifest_sha256": locked_manifest_hash,
        },
        "baseline_summary": str(baseline_path) if baseline_path else None,
        "baseline_median": baseline_median,
        "runs": run_results,
        "aggregate": aggregate,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print_table(run_results, aggregate)
    print(f"summary: {summary_path}")
    return summary_path


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_benchmark(args)
    except BenchmarkError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
