"""Argument checks that must fail before the benchmark prepares any workload.

Run with: python -m unittest discover -s benchmarks/AiDotNet.PyTorchParity/pytorch -p test_benchmark_arguments.py
"""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

import benchmark
import benchmark_telemetry


def arguments(**overrides):
    values = dict(models="mlp", batch_size=64, output=Path("report.json"), hifigan_fixture=None,
                  hifigan_workload_receipt=None, lstm_fixture=None, lstm_workload_receipt=None, lstm_numerics=None,
                  lstm_cpu_mkldnn=None, require_matched_workload=False)
    values.update(overrides)
    return SimpleNamespace(**values)


class BenchmarkArgumentTests(unittest.TestCase):
    def test_dcgan_rejects_singleton_training_batches_before_any_work(self):
        with self.assertRaisesRegex(ValueError, "BatchNorm1d"):
            benchmark.run(arguments(models="dcgan", batch_size=1))

    def test_hifigan_rejects_other_training_batch_sizes_before_any_work(self):
        with self.assertRaisesRegex(ValueError, "--batch-size 1"):
            benchmark.run(arguments(models="hifigan-v1", batch_size=64))

    def test_hifigan_receipt_requires_the_fixture(self):
        with self.assertRaisesRegex(ValueError, "requires --hifigan-fixture"):
            benchmark.run(arguments(hifigan_workload_receipt=Path("receipt.json")))

    def test_report_and_receipt_may_not_be_one_file(self):
        with tempfile.TemporaryDirectory(prefix="parity-arguments-") as temp:
            report = Path(temp) / "report.json"
            same = Path(temp) / "nested" / ".." / "report.json"
            for fixture, receipt in (("hifigan_fixture", "hifigan_workload_receipt"),
                                     ("lstm_fixture", "lstm_workload_receipt")):
                with self.subTest(fixture=fixture), self.assertRaisesRegex(ValueError, "resolve to the same file"):
                    benchmark._reject_artifact_collisions(
                        arguments(output=report, **{fixture: Path(temp) / "fixture", receipt: same}))

    def test_distinct_and_default_receipt_paths_are_accepted(self):
        with tempfile.TemporaryDirectory(prefix="parity-arguments-") as temp:
            report = Path(temp) / "report.json"
            benchmark._reject_artifact_collisions(arguments(output=report, hifigan_fixture=Path(temp) / "fixture"))
            benchmark._reject_artifact_collisions(arguments(output=report, lstm_fixture=Path(temp) / "fixture",
                                                            lstm_numerics=Path(temp) / "numerics"))
            benchmark._reject_artifact_collisions(arguments(output=report))


class DcganContractTests(unittest.TestCase):
    def test_a_step_updates_all_generator_statistics_once(self):
        import copy
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            model = benchmark.DCGAN64().train()
            reference = copy.deepcopy(model.generator)
            z, real = model.make_batch(2, torch.device("cpu"))
            with torch.no_grad():
                expected_samples = reference(z)
            samples = model._discriminator_samples(z)
            self.assertFalse(samples.requires_grad)
            torch.testing.assert_close(samples, expected_samples, atol=0, rtol=0)
            model.train_step(z, real)
            actual = dict(model.generator.named_buffers())
            expected = dict(reference.named_buffers())
            self.assertEqual(12, len(expected))  # Mean, variance and counter for each of four layers.
            self.assertEqual(expected.keys(), actual.keys())
            for name, value in expected.items():
                with self.subTest(buffer=name):
                    torch.testing.assert_close(actual[name], value, atol=0, rtol=0)

    def test_normalization_matches_the_csharp_projection_and_blocks(self):
        with torch.device("meta"):
            model = benchmark.DCGAN64()
        projection = [layer for layer in model.generator if isinstance(layer, torch.nn.BatchNorm1d)]
        up = [layer for layer in model.generator if isinstance(layer, torch.nn.BatchNorm2d)]
        down = [layer for layer in model.discriminator if isinstance(layer, torch.nn.BatchNorm2d)]
        self.assertEqual([1e-8], [layer.eps for layer in projection])
        self.assertEqual([1e-8] * 3, [layer.eps for layer in up])
        self.assertEqual([1e-8] * 3, [layer.eps for layer in down])


class PhaseMarkerTests(unittest.TestCase):
    def test_an_inactive_marker_reports_that_it_did_not_reset_the_peaks(self):
        import os
        previous = os.environ.pop("AIDOTNET_BENCH_PHASE_FILE", None)
        try:
            self.assertIs(benchmark_telemetry.mark_phase("mlp", "inference-b1-steady"), False)
        finally:
            if previous is not None:
                os.environ["AIDOTNET_BENCH_PHASE_FILE"] = previous

    def test_an_active_cpu_marker_writes_the_phase_and_does_not_claim_a_reset(self):
        import json
        import os
        with tempfile.TemporaryDirectory(prefix="parity-phase-") as temp:
            phases = Path(temp) / "phases.jsonl"
            saved = {key: os.environ.get(key) for key in ("AIDOTNET_BENCH_PHASE_FILE", "AIDOTNET_BENCH_DEVICE")}
            os.environ.update(AIDOTNET_BENCH_PHASE_FILE=str(phases), AIDOTNET_BENCH_DEVICE="cpu")
            try:
                self.assertIs(benchmark_telemetry.mark_phase("mlp", "inference-b1-steady"), False)
            finally:
                for key, value in saved.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
            record = json.loads(phases.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(record["phase"], "inference-b1-steady")


class PythonLaunchTests(unittest.TestCase):
    def test_a_relative_script_resolves_against_the_child_directory(self):
        import python_process
        # This directory also has a benchmark.py: the child's copy must win.
        with tempfile.TemporaryDirectory(prefix="parity-launch-") as temp:
            script = Path(temp) / "benchmark.py"
            script.write_text("", encoding="utf-8")
            resolved = python_process.resolve_script(["python", "benchmark.py"], temp)
            self.assertEqual(resolved, script.resolve())
            argv = python_process.bootstrap_argv(["python", "benchmark.py", "--x"], __file__,
                                                 Path(temp) / "receipt.json", cwd=temp)
            self.assertEqual(argv[argv.index("--target") + 1], str(script.resolve()))
            with self.assertRaises(ValueError):
                python_process.resolve_script(["python", "missing.py"], temp)

    def test_cleanup_reaps_the_launcher_when_a_descendant_refuses_access(self):
        import psutil
        import python_process
        from unittest import mock
        killed = []

        class Child:
            def __init__(self, pid, error=None):
                self.pid, self.error = pid, error

            def kill(self):
                if self.error is not None:
                    raise self.error
                killed.append(self.pid)

        class Launcher:
            pid = 4242

            def __init__(self):
                self.calls = []

            def poll(self):
                return None

            def kill(self):
                self.calls.append("kill")

            def wait(self, timeout=None):
                self.calls.append("wait")

        children = [Child(1, psutil.AccessDenied(1)), Child(2), Child(3, psutil.NoSuchProcess(3))]
        launcher = Launcher()
        with mock.patch.object(python_process.psutil, "Process",
                               return_value=SimpleNamespace(children=lambda recursive: children)):
            python_process.stop_launch(launcher)
        self.assertEqual(killed, [2])
        self.assertEqual(launcher.calls, ["kill", "wait"])


if __name__ == "__main__":
    unittest.main()
