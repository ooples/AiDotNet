"""Reference run of PCMCI on several recordings.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_recordings_reference.json, read by
SeriesLengthsTests: the values and p-values, [source][target][lag], of tigramite with analysis_mode='multiple'.

pip install tigramite==5.2.10.1
python scripts/reference-fixtures/causal_recordings.py
"""
import json
import pathlib

import numpy as np
from tigramite import data_processing
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_recordings_reference.json")


def main():
    rng = np.random.default_rng(8)
    lengths, parts = [30, 70, 45], []
    for length in lengths:
        x = np.zeros((length, 3))
        x[0] = rng.normal(size=3) * 5
        for t in range(1, length):
            x[t, 0] = 0.6 * x[t - 1, 0] + rng.normal()
            x[t, 1] = 0.3 * x[t - 1, 1] + 0.5 * x[t - 1, 0] + rng.normal()
            x[t, 2] = 0.4 * x[t, 1] + rng.normal()
        parts.append(np.round(x, 5))
    frame = data_processing.DataFrame(dict(enumerate(parts)), analysis_mode="multiple")
    found = PCMCI(frame, ParCorr(), verbosity=0).run_pcmci(tau_max=2, pc_alpha=0.2, alpha_level=0.05)
    OUT.write_text(json.dumps(dict(data=np.concatenate(parts).tolist(), lengths=lengths, maxLag=2,
                                   values=found["val_matrix"].tolist(), pValues=found["p_matrix"].tolist())) + "\n", newline="\n")
    print(np.round(found["val_matrix"], 3).tolist(), np.round(found["p_matrix"], 4).tolist())


if __name__ == "__main__":
    main()
