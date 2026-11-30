import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_rtx_qualification as qualification


class QualificationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.info = dict(models=qualification.run_matrix.MODELS, devices=["cuda", "cpu"], launches=9,
                         torchConfigurations={"cpu": ["torch-compile"], "cuda": ["torch-compile"]},
                         clockLocks=[{"sm": {"mhz": 1800, "exitCode": 0}}],
                         clockResets=[{"sm": {"exitCode": 0}}])
        self.rows = [dict(device=device, model=model, launch=launch, configuration=side,
                          operation="train", parameters=32, first_loss=1., last_loss=.5,
                          sm_mhz=1800 if device == "cuda" else None, flags="")
                     for device in self.info["devices"] for model in self.info["models"]
                     for launch in range(1, 10) for side in ("aidotnet", "torch-compile")]

    def verify(self):
        (self.directory / "protocol.json").write_text(json.dumps(self.info), encoding="utf-8")
        with patch.object(qualification.run_matrix, "collect", return_value=(self.rows, [])):
            qualification.verify(self.directory, 1800)

    def test_complete_protocol(self):
        self.assertEqual(19, len(self.info["models"]))
        self.verify()

    def test_missing_launch_and_clock_quality(self):
        self.rows.pop()
        self.rows[0]["sm_mhz"] = None
        with self.assertRaises(ValueError) as error:
            self.verify()
        self.assertIn("missing or unstable", str(error.exception))
        self.assertIn("Missing measurement", str(error.exception))

    def test_refused_lock(self):
        self.info["clockLocks"][0]["sm"]["exitCode"] = 1
        with self.assertRaisesRegex(ValueError, "acquired and reset"):
            self.verify()

    def test_loss_and_parameter_mismatch(self):
        self.rows[0].update(last_loss=2., parameters=17)
        with self.assertRaises(ValueError) as error:
            self.verify()
        self.assertIn("loss did not fall", str(error.exception))
        self.assertIn("parameter counts", str(error.exception))
