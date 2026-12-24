# Reference fixtures

Pinned Python generators that write the reference answers the model-family tests compare against
(issue #2809). The tests read only the committed JSON; nothing is downloaded or run at test time.

## Clustering

`clustering.py` writes
`tests/AiDotNet.Tests/ModelFamilyTests/Clustering/ReferenceData/clustering_reference.json`: for each
clustering model, the reference library's labels on the standardized Seeds data, plus the library
versions used. For a randomized algorithm the labels are the seed-0 run's (the anchor), and `perSeed`
holds one value per reference seed 1-50: the rows that seed's run differs from the anchor by. The test
fits AiDotNet with seeds 0-9 and requires its median mismatch to lie within the 5th-95th percentile of
`perSeed` (`ModelFamilyTests/Base/Reference/SeedDistribution.cs`, shared by every family; each case's
`statistic` field states the rule).

Regenerate:

```sh
python -m venv .venv-ref
.venv-ref/Scripts/pip install scikit-learn==1.10.0 scipy==1.18.1 numpy==2.5.5 river==0.27.0
.venv-ref/Scripts/pip install --no-deps pyclustering==0.10.1.2 kmedoids==0.5.5 scikit-fuzzy==0.5.0 \
    MiniSom==2.3.6 active-semi-supervised-clustering==0.0.1
.venv-ref/Scripts/python -I scripts/reference-fixtures/clustering.py
```

The script exits if any installed version differs from its `PINNED` table. Notes:

- The `--no-deps` packages pin old dependency ranges that would downgrade numpy and scikit-learn.
- `active-semi-supervised-clustering` imports `metric_learn`, which does not work with scikit-learn
  1.10; the script stubs that module (only the unused metric-learning classes need it), so do not
  install `metric-learn`.
- pyclustering still reads `numpy.warnings`; the script restores that alias.

Each case's reference string must equal the `Reference` property of its `{Model}Tests` class;
`ClusteringModelTestBase.Labels_MatchReferenceLibrary` checks this.

## Class weights

`class_weights.py` writes `ModelFamilyTests/Classification/ReferenceData/class_weights.json`: scikit-learn 1.10.0's
`compute_class_weight` for balanced classes, balanced classes counted by sample weight, and weights per label.
`TrainingWeightsTests` reads it.

## Linear models

`linear_models.py` writes `ModelFamilyTests/Regression/ReferenceData/linear_models.json`: scikit-learn 1.10.0's
`LinearRegression`, `Ridge`, `Lasso` and `ElasticNet` fits on uncentred, unscaled, collinear, wide, constant-feature and
tiny-target data. `LinearModelReferenceTests` reads it.

## Logistic regression

`logistic.py` writes `ModelFamilyTests/Regression/ReferenceData/logistic.json`: scikit-learn 1.10.0's `LogisticRegression`
with every penalty, with and without an intercept, sample weights and class weights, for two and three classes. The
script checks the optimality conditions of every fit before writing it. `LogisticRegressionReferenceTests` reads it.

`logistic-0.236.1.json` next to it is not generated: it holds files written by the published AiDotNet 0.236.1 package, the last
with `MultinomialLogisticRegression`, to test that they are refused with a clear message.

## Support vector classifiers

`svm.py` writes `ModelFamilyTests/Classification/ReferenceData/svm.json`: scikit-learn 1.10.0's `SVC` and `NuSVC` with every
kernel, sample weights, class weights and both ways to handle more than two classes, at the smallest tolerance LIBSVM reaches.
The probabilities depend on random folds, so the file holds their mean and spread over 400 seeds. `SupportVectorClassifierPaperTests`
and `NuSupportVectorClassifierPaperTests` read it. `svm-0.236.1.json` holds files written by the published AiDotNet 0.236.1
package and what that version predicted, for the tests that load older files.

## Support vector regression

`svr.py` writes `ModelFamilyTests/Regression/ReferenceData/svr.json`: scikit-learn 1.10.0's `SVR` with every kernel and row
weights, solved to double precision. `SupportVectorRegressionPaperTests` reads it, and `svr-0.236.1.json`, which holds files
written by the published AiDotNet 0.236.1 package and what that version predicted.

## Kernel ridge regression

`kernel_ridge.py` writes `ModelFamilyTests/Regression/ReferenceData/kernel-ridge.json`: scikit-learn's `KernelRidge` with the RBF,
Laplacian, polynomial, sigmoid and linear kernels, at an explicit gamma, at its defaults and at ours, and one singular case. `KernelGammaTests` reads it, and
`kernel-gamma-0.236.1.json`, which holds files written by the published AiDotNet 0.236.1 package and what that version predicted.

## Label chains

`label_chain.py` writes
`ModelFamilyTests/Classification/ReferenceData/label_chain.json`: scikit-learn's `ClassifierChain`, one logistic regression per label
and logistic regression over label combinations, read by `LabelChainPaperTests`.

## Nearest neighbors and naive Bayes

`knn.py` writes `ModelFamilyTests/Classification/ReferenceData/knn.json`: scikit-learn 1.10.0's `KNeighborsClassifier` and
`KNeighborsRegressor` with every metric and weighting. `KNeighborsClassifierPaperTests` and
`KNearestNeighborsRegressionPaperTests` read it. `naive_bayes.py` writes `naive_bayes.json` there: the five naive Bayes
classifiers with and without row weights, read by the tests in `NaiveBayesPaperTests.cs`. The files ending in `-0.236.1.json`
were written by the published AiDotNet 0.236.1 package.

## Linear support vector classifier

`linear_classifiers.py` writes `ModelFamilyTests/Classification/ReferenceData/linear_classifiers.json`: scikit-learn 1.10.0's
`SGDClassifier` (also as the passive-aggressive models), `Perceptron` and `RidgeClassifier`, every one with the rows in their given
order. `LinearClassifierReferenceTests` reads it, and `linear-0.236.1.json`, which holds files written by the published AiDotNet
0.236.1 package and what that version predicted.

`linear_svm.py` writes `ModelFamilyTests/Classification/ReferenceData/linear-svm.json`: scikit-learn 1.10.0's `LinearSVC` with
both losses, both penalties, sample weights, class weights, the intercept options and Crammer and Singer's method. The hinge
loss with a penalty on absolute weights and the mixed penalty are not in scikit-learn; SciPy solves those.
It also holds `CalibratedClassifierCV` with both values of `ensemble` around `LinearSVC` and `SVC`, with the folds of `CalibratedClassifier`.
`LinearSupportVectorClassifierPaperTests` reads it.

## Robust, beta and isotonic regression

`robust_beta_isotonic.py` writes `ModelFamilyTests/Regression/ReferenceData/robust_beta_isotonic.json`: statsmodels'
`RLM` with each weight function at its default constant, `BetaModel` with each link, and scikit-learn's isotonic
prediction between training points. `RobustBetaIsotonicReferenceTests` reads it.

## KMeans, DBSCAN, Gaussian mixtures and PCA

`classical_unsupervised.py` writes
`tests/AiDotNet.Tests/IntegrationTests/Clustering/ReferenceData/classical_unsupervised_reference.json`: scikit-learn's
exact results option by option (given centers for k-means, every metric for DBSCAN, every deterministic solver for
PCA, both weight priors of the Bayesian mixture), and the inertias of 1000 k-means seeds. It needs scikit-learn, scipy and
numpy at the versions above.

## Clustering evaluation

`clustering_evaluation.py` writes `clustering_evaluation_reference.json` to
`tests/AiDotNet.Tests/IntegrationTests/Clustering/ReferenceData`: scikit-learn's comparisons of labels with true classes, and
the gap statistic by its definition. It needs scikit-learn 1.10.0, scipy 1.18.1 and numpy 2.3.5.

## Classification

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

### Environment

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

### Regenerating

Run the generator from the repository root:

```sh
.venv/Scripts/python -I scripts/reference-fixtures/classification.py            # every fixture
.venv/Scripts/python -I scripts/reference-fixtures/classification.py GaussianNaiveBayes LabelSpreading   # only these
```

When you name fixtures, the generator merges them into the existing `fixtures.json`. It exits non-zero if any reference fails to fit.

If you change a reference expression, the test class's `Reference` property must equal the new expression character for character. `ClassificationReferenceCoverageTests` fails on any mismatch, and on any concrete classifier that has no fixture.

### Ordered logit at the MLE: `ordinal_logit.py`

`ordinal_logit.py` writes `ReferenceData/ordinal_logit_reference.json` for `OrdinalLogisticRegressionReferenceTests`
(issue #2886): the seeded data of the issue's reproduction, statsmodels `OrderedModel(distr="logit")` coefficients, cut
points and test probabilities, and a penalized fit (0.5 * penalty * ||beta||^2, cut points unpenalized). It needs only
numpy 2.5.5, scipy 1.18.1 and statsmodels 0.15.0 from the environment above:

```sh
.venv/Scripts/python -I scripts/reference-fixtures/ordinal_logit.py
```

## Time series: `timeseries.py`

Writes `tests/AiDotNet.Tests/ModelFamilyTests/TimeSeries/ReferenceData/timeseries_reference.json`.
Each case is keyed by the reference call (for example
`statsmodels.tsa.arima.model.ARIMA(order=(1,0,1), trend='c')`), holds the real series it was fitted
on (statsmodels datasets or the series embedded in the script), and lists one or more standard
estimators ("alternatives"), each with its forecasts, fitted parameters, a tolerance and the stored
reason for that tolerance. A test class names its case with `Reference`; `TimeSeriesModelTestBase`
passes a step when it matches any alternative.

### Regenerate

```sh
python -m venv aidotnet-ref
aidotnet-ref/bin/pip install numpy==2.5.5 scipy==1.18.1 statsmodels==0.15.0 scikit-learn==1.10.0 pandas==3.1.2
aidotnet-ref/bin/python -I scripts/reference-fixtures/timeseries.py --write   # rewrite the JSON (a few minutes)
aidotnet-ref/bin/python -I scripts/reference-fixtures/timeseries.py           # verify the stored JSON is current
```

The script refuses to run on library versions other than the pinned ones (`PINNED`), since the
reference optimisers' stopping points depend on them. The Python interpreter version is recorded in the
fixture as provenance but is not pinned, so the verify run ignores it; every library version and
every stored value is still compared. After changing the cases, run
`TimeSeriesReferenceCoverageTests`: it fails when a time-series model has no case, external
reference or exemption, and when a stored case is checked by no test.

`mixed_effects_robust_errors.py` prints the standard errors in `UnitTests/Regression/MixedEffectsRobustErrorTests.cs`.

## Scalers saved by a published release

`released_scalers/` writes
`tests/AiDotNet.Tests/IntegrationTests/Preprocessing/ReferenceData/released_scalers.json`: every scaler that release
0.236.1 could save, as that release wrote it, with its output. `TransformerPersistenceTests` loads those files, so a
change to the saved format that breaks existing files fails. It references the package, not this source tree:

```bash
cd scripts/reference-fixtures/released_scalers
dotnet run -c Release -- ../../../tests/AiDotNet.Tests/IntegrationTests/Preprocessing/ReferenceData/released_scalers.json
```
