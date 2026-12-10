# Reference fixtures

Generators for the reference-oracle checks of the model-family tests (issue #2809). Each script fits an
independent implementation of the same algorithm (scikit-learn, statsmodels, SciPy) on a stored public dataset and
writes its held-out predictions, with the tolerance and the reason for it, into the test tree. Nothing runs Python
at test time.

## Regression

`regression.py` writes `tests/AiDotNet.Tests/ModelFamilyTests/Regression/ReferenceData/`:

- `regression-references.json` - one entry per reference: the reference string a test class declares as its
  `Reference`, the AiDotNet model it checks, the dataset view (column subset, target transform), and either the
  reference prediction for every held-out row with its tolerance and reason, or - for a randomized estimator - the
  reference's predictions under 10 seeds.
- `randhie.csv`, `grunfeld.csv` - stored splits of the statsmodels datasets (diabetes is shared with
  `IntegrationTests/ScikitLearnParity/ReferenceData/diabetes.csv`).

To regenerate, create an environment with exactly the versions pinned at the top of the script (the script refuses
to run on any other) and run it isolated from the working directory:

```
python -m venv .venv-ref
.venv-ref/Scripts/pip install scikit-learn==1.10.0 statsmodels==0.15.0 scipy==1.18.1 numpy==2.5.5 pandas==3.1.2
.venv-ref/Scripts/python -I scripts/reference-fixtures/regression.py
```

The versions used are recorded in the JSON. Adding a model: add an `entry(...)` or `seed_entry(...)` with the
reference configured explicitly, regenerate, then declare `Reference` and `CreateReferenceModel` in the model's test
class. `RegressionReferenceCoverageTests` fails for any regression model type without one.
