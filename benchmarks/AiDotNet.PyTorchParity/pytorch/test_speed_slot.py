"""Tests for the reserved speed slot: the guard that keeps it out of the way, and what may become a receipt."""
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clock_test  # noqa: E402
import run_matrix as rm  # noqa: E402
import slot_guard  # noqa: E402
import speed_slot  # noqa: E402
from slot_guard import SlotClosed, SlotGuard  # noqa: E402

GAT = "AiDotNet.NeuralNetworks.GraphAttentionNetwork`1"
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


def smi(*lines, returncode=0, other_card=1):
    """nvidia-smi with these process LINES on the benchmark card, and another card at this load."""
    def run(command, **_):
        if any("utilization" in part for part in command):
            output = f"GPU-1, 0\nGPU-2, {other_card}"
        else:
            assert "-x" in command and "--id=GPU-1" in command
            entries = "".join(f"<process_info><pid>{pid}</pid><type>G</type><process_name>{name}</process_name></process_info>"
                              for pid, name in (line.split(",", 1) for line in lines))
            output = f"<nvidia_smi_log><gpu><processes>{entries}</processes></gpu></nvidia_smi_log>"
        return SimpleNamespace(returncode=returncode, stdout=output, stderr="")
    return run


class GuardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.hold = Path(temporary.name) / "hold"
        self.guard = SlotGuard("GPU-1", self.hold, datetime.now(timezone.utc) + timedelta(hours=1))
        for patch in (mock.patch.object(slot_guard, "POLL_SECONDS", 0.2), mock.patch.object(psutil, "cpu_percent", return_value=1.0)):
            patch.start()
            self.addCleanup(patch.stop)

    def reason(self, *lines, **options):
        with mock.patch.object(slot_guard.subprocess, "run", smi(*lines, **options)):
            try:
                self.guard.require_free()
            except SlotClosed as closed:
                return str(closed)
        return None

    def test_a_free_machine_is_free(self):
        self.assertIsNone(self.reason(f"{os.getpid()}, C:\\python.exe", "12, C:\\Corsair\\iCUE.exe"))

    def test_another_program_on_the_gpu_closes_the_slot_without_being_named(self):
        reason = self.reason("12, D:\\private\\secret.exe")
        self.assertIn("1 other program(s)", reason)
        self.assertNotIn("secret", reason)

    def test_hold_during_last_poll_invalidates_even_a_successful_exit(self):
        child = mock.Mock()
        child.wait.side_effect = lambda timeout: self.hold.touch() or 0
        child.poll.return_value = 0
        with mock.patch.object(slot_guard.subprocess, "Popen", return_value=child), self.assertRaisesRegex(SlotClosed, "hold file"):
            self.guard.run(SLEEP)

    def test_guarded_probe_preserves_json_and_subprocess_errors(self):
        def run(command, **kwargs):
            kwargs["stdout"].write('probe starting\n{"medianSmClock": 1725}\n')
            kwargs["stderr"].write("probe details")
            return code

        guard = SimpleNamespace(run=run)
        code = 0
        self.assertEqual(rm.gpu_clock_probe({}, guard)["medianSmClock"], 1725)
        code = 9
        with self.assertRaises(slot_guard.subprocess.CalledProcessError) as error:
            rm.gpu_clock_probe({}, guard)
        self.assertEqual(error.exception.returncode, 9)
        self.assertEqual(error.exception.stderr, "probe details")

    def test_work_on_the_other_card_closes_the_slot(self):
        self.assertIn("another card", self.reason(other_card=80))
        with mock.patch.object(slot_guard.subprocess, "run", smi(other_card=80)), self.assertRaises(SlotClosed):
            self.guard.run(SLEEP)

    def test_an_unreadable_process_list_a_busy_processor_a_hold_file_and_the_end_close_the_slot(self):
        self.assertIn("could not list", self.reason(returncode=9))
        with mock.patch.object(psutil, "cpu_percent", return_value=60.0):
            self.assertIn("60% busy", self.reason())
        self.hold.touch()
        self.assertIn("hold file", self.reason())
        self.hold.unlink()
        self.guard.end = datetime.now(timezone.utc)
        self.assertIn("over", self.reason())

    def test_a_process_that_runs_undisturbed_returns_its_exit_code(self):
        with mock.patch.object(slot_guard.subprocess, "run", smi()), mock.patch.object(slot_guard, "BUSY_CPU_PERCENT", 1000):
            self.assertEqual(self.guard.run([sys.executable, "-c", "import time; time.sleep(1); raise SystemExit(3)"]), 3)

    def test_a_newcomer_stops_only_the_measurement(self):
        before = {p.pid for p in psutil.Process().children()}
        started = time.monotonic()
        with mock.patch.object(slot_guard.subprocess, "run", smi("12, other.exe")), self.assertRaises(SlotClosed):
            self.guard.run(SLEEP)
        self.assertLess(time.monotonic() - started, 30)
        self.assertEqual({p.pid for p in psutil.Process().children()} - before, set())

    def test_processor_load_of_others_stops_the_measurement(self):
        with mock.patch.object(slot_guard.subprocess, "run", smi()), mock.patch.object(slot_guard, "BUSY_CPU_PERCENT", -1000), \
                self.assertRaisesRegex(SlotClosed, "of the processor"):
            self.guard.run(SLEEP)


class ArmTests(unittest.TestCase):
    def test_a_report_without_the_triton_loss_is_not_the_triton_arm(self):
        arm = "torch-cudagraphs-fused-triton"
        report = dict(framework="PyTorch", results=[{}], device="cuda", torch_num_threads=rm.THREADS, cuda_available=True,
                      protocol=dict(rm.ARMS[arm]["protocol"], compile_rnn=False, compiled_graphs={"mlp": 2}))
        rm.check_protocol(report, arm, "mlp", "cuda")
        del report["protocol"]["loss_impl"]
        with self.assertRaisesRegex(ValueError, "loss_impl"):
            rm.check_protocol(report, arm, "mlp", "cuda")

    def test_the_arm_runs_only_rows_trained_with_cross_entropy(self):
        info = dict(torchConfigurations={"cuda": list(rm.ARMS)}, configurationModels={a: list(s["models"]) for a, s in rm.ARMS.items() if "models" in s})
        self.assertIn("torch-cudagraphs-fused-triton", rm.sides_for(info, "cuda", "resnet50"))
        self.assertNotIn("torch-cudagraphs-fused-triton", rm.sides_for(info, "cuda", "ddpm"))


class ClockTaskTests(unittest.TestCase):
    def test_the_tasks_replace_nvidia_smi_only_when_named(self):
        with mock.patch.object(rm, "GPU_ID", "GPU-1"), mock.patch.object(rm.subprocess, "run") as run:
            with mock.patch.dict(os.environ, {"AIDOTNET_CLOCK_TASKS": "Clock"}):
                rm.set_clock("-lgc", "1800,1800")
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("-Name") + 1], "ClockLock")
            self.assertEqual(command[-1], "--id=GPU-1 -lgc 1800,1800")
            with mock.patch.dict(os.environ, {"AIDOTNET_CLOCK_TASKS": ""}):
                rm.set_clock("-rgc")
            self.assertEqual(run.call_args.args[0], ["nvidia-smi", "--id=GPU-1", "-rgc"])


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.info = dict(models=["gat"], launches=9, smoke=False, ai=dict(commit="c" * 40, changes=""), started="2027-01-01T01:00:00+00:00",
                         gpu="GPU", cpu="CPU", clockLockRequest=dict(sm=1800, mem=None), torch="2.14.1")
        self.rows = [dict(model="gat", device="cuda", launch=n, configuration=side, operation=operation, batch=1, parameters=10, ms=ms,
                          first_loss=2.0, last_loss=1.0, sm_mhz=1800, flags="")
                     for n in range(1, 10) for operation in ("train", "inference") for side, ms in (("aidotnet", 1.0), ("torch-compile", 2.0))]

    def receipt(self, model=GAT):
        (self.directory / "protocol.json").write_text(json.dumps(self.info), encoding="utf-8")
        (self.directory / "assemblies.json").write_text(json.dumps(dict(tensorsLibrary={"AiDotNet.Tensors/1.0.0": "package"})), encoding="utf-8")
        with mock.patch.object(rm, "collect", return_value=(self.rows, [])):
            return speed_slot.receipt(model, self.directory)

    def test_source_hash_matches_the_record_checker_for_mixed_line_endings(self):
        source = self.directory / "helper.cs"
        source.write_bytes(b"\xef\xbb\xbfA\r\nB\r\r\nC\rD")
        self.assertEqual(speed_slot.text_hash(source), hashlib.sha256(b"A\nB\r\nC\rD").hexdigest())

    def test_a_clean_run_gives_a_receipt_with_medians_and_sources(self):
        receipt = self.receipt()
        self.assertEqual([(m["operation"], m["aiDotNetMs"], m["pytorchMs"]) for m in receipt["measurements"]],
                         [("train", 1.0, 2.0), ("inference", 1.0, 2.0)])
        self.assertIn("src/NeuralNetworks/GraphAttentionNetwork.cs", receipt["sources"])

    def test_a_flagged_partial_short_or_modified_run_gives_none(self):
        self.rows[0]["flags"] = "busy-cpu"
        self.assertRaisesRegex(ValueError, "busy-cpu", self.receipt)
        self.rows[0]["flags"] = ""
        last = self.rows.pop()
        self.assertRaisesRegex(ValueError, "missing-launches", self.receipt)
        self.rows.append(last)
        self.info["launches"] = 3
        self.assertRaisesRegex(ValueError, "full measurement", self.receipt)
        self.info["launches"] = 9
        self.info["ai"]["changes"] = " M src/x.cs"
        self.assertRaisesRegex(ValueError, "uncommitted", self.receipt)

    def test_pilots_require_their_own_full_model_cuda_rows(self):
        medical = "AiDotNet.ComputerVision.Segmentation.Medical.MedicalSAM2`1"
        self.info.update(models=["medical-sam2"], devices=["cuda"],
                         rowArguments={"medical-sam2": rm.row_arguments("medical-sam2", smoke=False)})
        for row in self.rows:
            row["model"] = "medical-sam2"
        self.assertEqual(2, len(self.receipt(medical)["measurements"]))
        self.info["rowArguments"]["medical-sam2"] = rm.row_arguments("medical-sam2", smoke=True)
        self.assertRaisesRegex(ValueError, "CUDA measurements", self.receipt, medical)
        self.info["rowArguments"]["medical-sam2"] = rm.row_arguments("medical-sam2", smoke=False)
        self.info.update(devices=["cpu"])
        self.assertRaisesRegex(ValueError, "CUDA measurements", self.receipt, medical)
        self.info.update(devices=["cuda"])
        self.rows = [row for row in self.rows if row["operation"] == "train"]
        self.assertRaisesRegex(ValueError, "CUDA measurements", self.receipt, medical)

    def test_each_pilot_has_its_own_scope_and_source_dependencies(self):
        expected = {
            "DeepCoralClassifier": ("deep-coral", "model", "deep_coral"),
            "MedicalSAM2": ("medical-sam2", "model", "medical_sam2"),
            "Pheme": ("pheme-text-to-semantic", "stage", "pheme"),
            "Vevo": ("vevo-text-to-content-style", "stage", "vevo"),
            "MaskGCT": ("mask-gct-duration", "stage", "mask_gct"),
            "EmotiVoice": ("emoti-voice-style", "stage", "emoti_voice"),
        }
        pilots = {model.rsplit(".", 1)[-1].split("`")[0]: (model, spec) for model, spec in rm.PILOTS.items()}
        for name, (row, scope, module) in expected.items():
            with self.subTest(model=name):
                model, spec = pilots[name]
                self.assertEqual((row, scope), (spec["row"], spec["scope"]))
                sources = speed_slot.sources(model)
                self.assertIn(f"benchmarks/AiDotNet.PyTorchParity/pytorch/{module}.py", sources)
                if module != "deep_coral":
                    self.assertIn("benchmarks/AiDotNet.PyTorchParity/pytorch/pilot_weights.py", sources)

    def test_stage_measurements_are_never_signed_as_whole_models(self):
        for model, spec in rm.PILOTS.items():
            self.assertIn(spec["row"], rm.SELECTABLE_MODELS)
            if spec["scope"] == "stage":
                self.assertNotIn(model, speed_slot.ROWS)
                self.assertRaisesRegex(ValueError, "No full-model", self.receipt, model)
            else:
                self.assertEqual([spec["row"]], speed_slot.ROWS[model])

    def test_every_listed_row_exists_and_every_class_is_found(self):
        for model, rows in speed_slot.ROWS.items():
            self.assertLessEqual(set(rows), set(rm.SELECTABLE_MODELS))
            sources = speed_slot.sources(model)
            for path in ("Directory.Packages.props", "benchmarks/AiDotNet.PyTorchParity/New-SpeedEnvironment.ps1",
                         "benchmarks/AiDotNet.PyTorchParity/pytorch/requirements.txt"):
                self.assertIn(path, sources, model)
            if "deep-coral" in rows:
                for path in ("src/TransferLearning/DomainAdaptation/DomainAdaptationClassifierBase.cs",
                             "src/Models/Options/DomainAdaptationClassifierOptions.cs",
                             "src/Helpers/TrainingWeights.cs", "src/AnomalyDetection/AnomalyTensorOps.cs",
                             "benchmarks/AiDotNet.PyTorchParity/DeepCoralBench.cs",
                             "benchmarks/AiDotNet.PyTorchParity/pytorch/deep_coral.py"):
                    self.assertIn(path, sources)
            if "medical-sam2" in rows:
                self.assertIn("src/ComputerVision/Segmentation/Common/SegmentationModelBase.cs", sources)
            if "hifigan-v1" in rows:
                self.assertIn("src/TextToSpeech/Vocoders/HiFiGanModules.cs", sources)
                self.assertIn("src/TextToSpeech/Vocoders/HiFiGANOptions.cs", sources)
            if "resnet50" in rows:
                self.assertIn("src/NeuralNetworks/ResNetTrunk.cs", sources)


class WindowTests(unittest.TestCase):
    def test_only_the_agreed_hours_count_and_enough_time_must_be_left(self):
        def at(hour, minute=0, needed=30):
            return slot_guard.window_end(timedelta(minutes=needed), datetime(2027, 1, 1, hour, minute, tzinfo=timezone.utc))
        self.assertEqual(at(1).hour, 5)
        for hour, minute in ((0, 59), (4, 30), (5, 0), (13, 0)):
            self.assertRaises(SlotClosed, at, hour, minute)


class ClockTestTests(unittest.TestCase):
    """The clock test against a machine in memory, so that each way to fail is seen to fail."""

    def setUp(self):
        self.now = datetime(2027, 1, 1, 1, 30, tzinfo=timezone.utc)
        self.starts = {"ClockLock": self.now, "ClockWatchdog": self.now + timedelta(minutes=10), "ClockReset": self.now - timedelta(days=1)}
        self.release = self.now + timedelta(minutes=70)
        self.guard = SimpleNamespace(require_free=lambda: None, closed=lambda: None)
        self.started = []

        def wait(moment, guard):
            if reason := guard.closed():
                raise SlotClosed(reason)
            self.now = max(self.now, moment)
        clock = mock.Mock(wraps=datetime)
        clock.now.side_effect = lambda tz=None: self.now
        for name, value in dict(wait_until=wait, last_start=self.starts.get, start_task=self.started.append, datetime=clock,
                                clock_under_load=lambda guard: 1800 if self.now < self.release else 2025).items():
            patch = mock.patch.object(clock_test, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def verify(self, result="cancelled"):
        return clock_test.verify(self.guard, "Clock", 1800, result)

    def test_a_watchdog_that_restarts_and_releases_passes(self):
        self.assertIsNone(self.verify())

    def test_reset_during_second_wait_invalidates_watchdog_result(self):
        def probe(guard):
            if self.now >= self.release:
                self.starts["ClockReset"] = self.release
                return 2025
            return 1800

        with mock.patch.object(clock_test, "clock_under_load", probe):
            self.assertIn("reset task ran", self.verify())

    def test_every_other_outcome_fails(self):
        start = self.now
        self.assertIn("not cancelled", self.verify("success"))
        self.release = start + timedelta(minutes=60)
        self.assertIn("did not restart", self.verify())
        self.now, self.release = start, start + timedelta(days=1)
        self.assertIn("did not release", self.verify())
        self.now = start + timedelta(minutes=71)
        self.assertIn("too late", self.verify())
        self.now, self.starts["ClockReset"] = start, start + timedelta(minutes=20)
        self.assertIn("reset task ran", self.verify())
        self.starts["ClockReset"], self.starts["ClockWatchdog"] = start - timedelta(days=1), start
        self.assertIn("second time", self.verify())

    def run_main(self, stage, **patches):
        with mock.patch.dict(os.environ, {"AIDOTNET_CLOCK_TASKS": "Clock"}), mock.patch.object(rm, "GPU_ID", None), \
                mock.patch.object(rm, "sole_visible_gpu_id", return_value="GPU-1"), mock.patch.object(clock_test, "SlotGuard", return_value=self.guard), \
                mock.patch.multiple(clock_test, window_end=lambda needed: self.now, **patches), mock.patch("builtins.print"):
            return clock_test.main([stage, "--clock", "1800", "--hold-file", "hold", "--lock-result", "cancelled"])

    def test_only_a_passed_lock_stage_leaves_the_clock_locked(self):
        self.assertEqual((self.run_main("lock", lock=lambda *a: None), self.started), (0, []))
        self.assertEqual((self.run_main("lock", lock=lambda *a: "refused"), self.started), (1, ["ClockReset"]))

    def test_the_clock_is_released_at_once_when_anyone_needs_the_card(self):
        self.guard.closed = lambda: "1 other program(s) use the GPU"
        self.assertEqual((self.run_main("verify"), self.started), (1, ["ClockReset"]))


if __name__ == "__main__":
    unittest.main()
