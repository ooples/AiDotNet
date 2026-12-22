"""Generate the class-weight references checked by TrainingWeightsTests.

Run from the repository root with scikit-learn 1.10.0 and numpy 2.5.5 (see README.md in this folder):

    python -I scripts/reference-fixtures/class_weights.py
"""

import json
import os
import sys

import numpy as np
import sklearn
from sklearn.utils.class_weight import compute_class_weight

PINNED = {"sklearn": "1.10.0", "numpy": "2.5.5"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "Classification", "ReferenceData", "class_weights.json")

versions = {"sklearn": sklearn.__version__, "numpy": np.__version__}
if versions != PINNED:
    sys.exit(f"Pinned versions required {PINNED}; found {versions}")

y = np.array([1, 1, 1, 5, 9, 9, 1, 5])
w = np.array([0.5, 2.0, 0.0, 1.5, 3.0, 0.25, 1.0, 4.0])
classes = np.unique(y)
cases = {
    "balanced": compute_class_weight("balanced", classes=classes, y=y),
    "balancedBySampleWeight": compute_class_weight("balanced", classes=classes, y=y, sample_weight=w),
    "custom": compute_class_weight({5: 2.5, 9: 0.75}, classes=classes, y=y),
}
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump({"versions": versions, "labels": y.tolist(), "sampleWeights": w.tolist(),
               "classes": classes.tolist(), **{k: v.tolist() for k, v in cases.items()}}, f, indent=2)
    f.write("\n")
