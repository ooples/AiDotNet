"""Reference values of convergent cross mapping.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_ccm_reference.json, read by CcmReferenceTests. For
the coupled logistic maps of Sugihara et al. (2012), where column 0 drives column 1, and for a third unrelated map it holds the
skill of pyEDM with every other time as a candidate, [cause][effect], for some numbers E of past values, and the E, from 1 to 10,
with which pyEDM predicts each column best one step ahead.

pip install pyEDM==2.6.0
python scripts/reference-fixtures/causal_ccm.py
"""
import json
import pathlib

import numpy as np
import pandas as pd
import pyEDM

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_ccm_reference.json")
ROWS = 200


def maps():
    x = np.zeros((ROWS + 100, 3))
    x[0] = 0.4, 0.2, 0.3
    for t in range(1, len(x)):
        a, b, c = x[t - 1]
        x[t] = a * (3.8 - 3.8 * a), b * (3.5 - 3.5 * b - 0.1 * a), c * (3.7 - 3.7 * c)
    return np.round(x[100:], 8)


def main():
    x = maps()
    names = ["a", "b", "c"]
    frame = pd.DataFrame(x, columns=names)
    frame.insert(0, "time", np.arange(1, ROWS + 1))
    skills = {}
    for size in (1, 2, 4):
        skill = np.zeros((3, 3))
        for effect in range(3):
            for cause in range(3):
                if cause != effect:
                    out = pyEDM.Simplex(dataFrame=frame, columns=names[effect], target=names[cause], lib=f"1 {ROWS}",
                                        pred=f"1 {ROWS}", E=size, Tp=0, showPlot=False)
                    out = out.dropna()
                    skill[cause, effect] = np.corrcoef(out["Observations"], out["Predictions"])[0, 1]
        skills[str(size)] = skill.tolist()
    best = []
    for name in names:
        table = pyEDM.EmbedDimension(dataFrame=frame, columns=name, target=name, lib=f"1 {ROWS}", pred=f"1 {ROWS}", maxE=10,
                                     showPlot=False)
        print(table["rho"].to_numpy())
        best.append(int(table["E"][table["rho"].idxmax()]))
    OUT.write_text(json.dumps(dict(data=x.tolist(), skills=skills, dimensions=best)) + "\n", newline="\n")
    print(json.dumps(skills), best)


if __name__ == "__main__":
    main()
