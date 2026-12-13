# Reference fixtures

`classification.py` writes the expected answers that the classification model-family tests compare against. It writes them to `tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/`:

- `datasets.json` holds the train/test splits.
- `fixtures.json` holds one entry per AiDotNet classifier.

Each fixture records:

- the reference expression it was made from;
- the expected held-out labels and class probabilities;
- the disagreement bound and probability tolerance, each with the reason for its value.

Bounds are measured from the reference itself:

- **exact**: the reference has no freedom, so the bound is 0 and probabilities must agree to 1e-9.
- **solver_spread**: the bound is the largest difference between equivalent reference solvers or settings.
- **seed_spread**: the expected labels are the vote of 10 seeds. The bound is how far one seed lands from the vote of the other nine.

## Environment

The generator checks these versions at start-up and refuses to run on any other version. The list is the `PINNED` dictionary in `classification.py`.

| package | version |
| --- | --- |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.10.0 |
| statsmodels | 0.15.0 |
| imbalanced-learn | 0.14.2 |
| river | 0.27.0 |
| sktime | 1.3.0 |
| lightgbm | 4.7.0 |
| ngboost | 0.6.1 |
| interpret-core | 0.7.8 |

Some of these packages pin older numpy or scikit-learn versions than the ones above. Install them without their dependencies so pip leaves the pinned core packages in place:

```sh
python -m venv .venv
.venv/Scripts/python -m pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 statsmodels==0.15.0 pandas
.venv/Scripts/python -m pip install --no-deps imbalanced-learn==0.14.2 river==0.27.0 sktime==1.3.0 \
    lightgbm==4.7.0 ngboost==0.6.1 interpret-core==0.7.8 scikit-multilearn==0.2.0 \
    sklearn-compat scikit-base sympy mpmath tqdm numba llvmlite
```

## Regenerating

Run the generator from the repository root:

```sh
.venv/Scripts/python -I scripts/reference-fixtures/classification.py            # every fixture
.venv/Scripts/python -I scripts/reference-fixtures/classification.py GaussianNaiveBayes LabelSpreading   # only these
```

When you name fixtures, the generator merges them into the existing `fixtures.json`. It exits non-zero if any reference fails to fit.

If you change a reference expression, the test class's `Reference` property must equal the new expression character for character. `ClassificationReferenceCoverageTests` fails on any mismatch, and on any concrete classifier that has no fixture.
