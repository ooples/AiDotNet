"""Tests for the reserved speed slot: the guard that keeps it out of the way, and what may become a receipt."""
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
import run_matrix as rm  # noqa: E402
import slot_guard  # noqa: E402
import speed_slot  # noqa: E402
from slot_guard import SlotClosed, SlotGuard  # noqa: E402

GAT = "AiDotNet.NeuralNetworks.GraphAttentionNetwork`1"
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


def smi(*lines, returncode=0, other_card=1):
    """nvidia-smi with these process LINES on the benchmark card, and another card at this load."""
    def run(command, **_):
        output = ["GPU-1, 0", f"GPU-2, {other_card}"] if any("utilization" in part for part in command) else lines
        return SimpleNamespace(returncode=returncode, stdout="\n".join(output), stderr="")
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

    def receipt(self):
        (self.directory / "protocol.json").write_text(json.dumps(self.info), encoding="utf-8")
        (self.directory / "assemblies.json").write_text(json.dumps(dict(tensorsLibrary={"AiDotNet.Tensors/1.0.0": "package"})), encoding="utf-8")
        with mock.patch.object(rm, "collect", return_value=(self.rows, [])):
            return speed_slot.receipt(GAT, self.directory)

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

    def test_every_listed_row_exists_and_every_class_is_found(self):
        for model, rows in speed_slot.ROWS.items():
            self.assertLessEqual(set(rows), set(rm.MODELS))
            self.assertTrue(speed_slot.sources(model), model)


if __name__ == "__main__":
    unittest.main()
