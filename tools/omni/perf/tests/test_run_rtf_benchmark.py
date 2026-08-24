#!/usr/bin/env python3

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[1] / "run_rtf_benchmark.py"
SPEC = importlib.util.spec_from_file_location("run_rtf_benchmark", MODULE_PATH)
assert SPEC and SPEC.loader
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "batch_pooled_report_0.5191.json"


class ParseReportTests(unittest.TestCase):
    def test_extracts_official_05191_report(self):
        parsed = BENCHMARK.parse_report(FIXTURE)
        self.assertEqual(parsed["batch_core_rtf"], 0.5191)
        self.assertEqual(parsed["full_rtf"], 0.5801)
        self.assertEqual(parsed["core_frames"], 10)
        self.assertEqual(parsed["core_stage_rtf"]["token2wav"], 0.1506)
        self.assertEqual(parsed["speak_to_wav_mean_ms"], 790.5)

    def test_rejects_false_validity(self):
        report = json.loads(FIXTURE.read_text(encoding="utf-8"))
        report["batch_validity"]["score_eligible"] = False
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "batch_pooled_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(BENCHMARK.BenchmarkError, "score_eligible"):
                BENCHMARK.parse_report(path)

    def test_rejects_failed_worker(self):
        report = json.loads(FIXTURE.read_text(encoding="utf-8"))
        report["workers"][0]["rc"] = 1
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "batch_pooled_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(BENCHMARK.BenchmarkError, "integer rc=0"):
                BENCHMARK.parse_report(path)

    def test_accepts_official_minimum_core_frames(self):
        report = json.loads(FIXTURE.read_text(encoding="utf-8"))
        report["n_core_frames"] = 3
        report["rtf"]["core"]["n_frames"] = 3
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "batch_pooled_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            parsed = BENCHMARK.parse_report(path)
        self.assertEqual(parsed["core_frames"], 3)

    def test_rejects_below_official_minimum_core_frames(self):
        report = json.loads(FIXTURE.read_text(encoding="utf-8"))
        report["n_core_frames"] = 2
        report["rtf"]["core"]["n_frames"] = 2
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "batch_pooled_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(BENCHMARK.BenchmarkError, ">= 3"):
                BENCHMARK.parse_report(path)

    def test_rejects_multiple_workers(self):
        report = json.loads(FIXTURE.read_text(encoding="utf-8"))
        report["workers"].append(dict(report["workers"][0]))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "batch_pooled_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(BENCHMARK.BenchmarkError, "exactly one worker"):
                BENCHMARK.parse_report(path)

    def test_requires_unique_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(BENCHMARK.BenchmarkError, "found 0"):
                BENCHMARK.find_unique_report(root)
            for name in ("a", "b"):
                directory = root / name
                directory.mkdir()
                (directory / "batch_pooled_report.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(BENCHMARK.BenchmarkError, "found 2"):
                BENCHMARK.find_unique_report(root)


class OrchestrationTests(unittest.TestCase):
    def test_mode_defaults(self):
        parser = BENCHMARK.build_parser()
        base = ["--config", "config.env", "--label", "test"]
        self.assertEqual(parser.parse_args(base).mode, "official")
        for mode, expected in BENCHMARK.MODES.items():
            args = parser.parse_args(base + ["--mode", mode])
            self.assertEqual(BENCHMARK.MODES[args.mode], expected)

    def test_effective_config_applies_fixed_values_last(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.env"
            target = root / "effective.env"
            source.write_text("RTS_MAX_RETRIES=9\n", encoding="utf-8")
            BENCHMARK.write_effective_config(target, source, {"RTS_MAX_RETRIES": "0", "EVAL_SEED": "42"})
            lines = target.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines[0].startswith("source "))
            self.assertGreater(lines.index("export RTS_MAX_RETRIES=0"), 0)

    def test_dry_run_does_not_launch_subprocess(self):
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary)
            args = BENCHMARK.build_parser().parse_args([
                "--config", str(results / "config.env"),
                "--label", "dry-test",
                "--results-root", str(results),
                "--dry-run",
            ])
            fake_input = {"path": "cases", "files": [], "sha256": "input-hash"}
            with mock.patch.object(BENCHMARK, "load_config", return_value={}), \
                    mock.patch.object(BENCHMARK, "git_metadata", return_value={"commit": "abc", "dirty": True, "status": []}), \
                    mock.patch.object(BENCHMARK, "hash_test_cases", return_value=fake_input), \
                    mock.patch.object(BENCHMARK, "verify_locked_manifest", return_value="manifest-hash"), \
                    mock.patch.object(BENCHMARK, "collect_model_hashes", return_value={}), \
                    mock.patch.object(BENCHMARK.subprocess, "run") as run_process, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertIsNone(BENCHMARK.run_benchmark(args))
            run_process.assert_not_called()
            self.assertIn("run_eval.sh rts --run-dir", output.getvalue())
            self.assertFalse((results / "abc" / "dry-test").exists())


class AcceptanceTests(unittest.TestCase):
    def test_accepts_exact_one_percent_improvement(self):
        result = BENCHMARK.evaluate_acceptance([0.99, 0.99, 0.99], 1.0)
        self.assertTrue(result["accepted"])
        self.assertTrue(result["median_pass"])

    def test_rejects_less_than_one_percent_improvement(self):
        result = BENCHMARK.evaluate_acceptance([0.990001, 0.990001, 0.990001], 1.0)
        self.assertFalse(result["accepted"])
        self.assertFalse(result["median_pass"])

    def test_rejects_single_run_over_two_percent_regression(self):
        result = BENCHMARK.evaluate_acceptance([0.90, 0.90, 1.020001], 1.0)
        self.assertFalse(result["accepted"])
        self.assertFalse(result["worst_run_pass"])

    def test_quick_run_is_not_acceptance_eligible(self):
        result = BENCHMARK.evaluate_acceptance([0.50], 0.5191)
        self.assertFalse(result["eligible"])
        self.assertIsNone(result["accepted"])


if __name__ == "__main__":
    unittest.main()
