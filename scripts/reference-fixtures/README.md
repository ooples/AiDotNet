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

## Multi-label classifiers

`multi_label.py` writes `ModelFamilyTests/Classification/ReferenceData/multi_label_reference.json`: label probabilities of
scikit-learn 1.9.1 (numpy 2.5.3) for `MultiOutputClassifier`, `ClassifierChain` in two orders, Gaussian naive Bayes on the
label combinations (label powerset), and ML-kNN's formula on scikit-learn's neighbors. `MultiLabelReferenceTests` reads it.

## Linear models

`linear_models.py` writes `ModelFamilyTests/Regression/ReferenceData/linear_models.json`: scikit-learn 1.10.0's
`LinearRegression`, `Ridge`, `Lasso` and `ElasticNet` fits on uncentred, unscaled, collinear, wide, constant-feature and
tiny-target data. `LinearModelReferenceTests` reads it.

## Bayesian and isotonic regression

`bayesian_isotonic.py` writes `ModelFamilyTests/Regression/ReferenceData/bayesian_isotonic.json`: scikit-learn 1.10.0's
`BayesianRidge` with estimated and fixed precisions on the data of `linear_models.py`, and its `IsotonicRegression` with every
direction, bounds, weights and ties. `BayesianRegressionPaperTests` and `IsotonicRegressionPaperTests` read it.

## Total least squares with a penalty

`penalized_total_least_squares.py` writes `ModelFamilyTests/Regression/ReferenceData/penalized_total_least_squares.json`: the
minimum of the L2-penalized total least squares objective on the data of `linear_models.py`, found by SciPy 1.18.1's
general-purpose optimizers. `OrthogonalRegressionPaperTests` reads it.

## Generalized linear models

`generalized_linear_models.py` writes `ModelFamilyTests/Regression/ReferenceData/generalized_linear_models.json`:
scikit-learn 1.10.0's `PoissonRegressor`, `GammaRegressor` and `TweedieRegressor`, and statsmodels 0.15.0's `GLM` with every
link, its L1 penalty and `NegativeBinomial`, each with and without an intercept and row weights.
`GeneralizedLinearModelReferenceTests` reads it.

## Generalized additive models

`generalized_additive_models.py` writes `ModelFamilyTests/Regression/ReferenceData/generalized_additive_models.json`: pyGAM
0.12.0's predictions, degrees of freedom, dispersion and chosen smoothing for five distributions, and Bayesian intervals of
the mean from the same matrices. `GeneralizedAdditiveModelPaperTests` reads it.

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

## Linear support vector classifier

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

## Anomaly detection: `anomaly_detectors.py`

Writes `tests/AiDotNet.Tests/UnitTests/AnomalyDetection/ReferenceData/anomaly_detector_reference.json`: thresholds,
scores and labels of the tabular detectors from scikit-learn, PyOD, SciPy and numpy (the papers' definitions where no
library follows them: COF, SOS, LOCI, INFLO, LoOP and the weighted ABOD), on plain, constant-column,
duplicated, high-dimensional and missing-value data. The isolation forest is stored as the mean and standard deviation of
each row's score over 50 seeds. `AnomalyDetectorLibraryReferenceTests` compares every case.

```sh
python -m venv .venv-anomaly
.venv-anomaly/Scripts/pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 pyod==3.6.10 hdbscan==0.8.44
.venv-anomaly/Scripts/python -I scripts/reference-fixtures/anomaly_detectors.py --write   # rewrite the JSON (minutes)
.venv-anomaly/Scripts/python -I scripts/reference-fixtures/anomaly_detectors.py           # verify the stored JSON
```

## Clustering evaluation

`clustering_evaluation.py` writes `clustering_evaluation_reference.json` to
`tests/AiDotNet.Tests/IntegrationTests/Clustering/ReferenceData`: scikit-learn's comparisons of labels with true classes, and
the gap statistic by its definition. It needs scikit-learn 1.10.0, scipy 1.18.1 and numpy 2.3.5.

## Regression trees, option by option

`tree_regression.py` writes
`tests/AiDotNet.Tests/IntegrationTests/Regression/ReferenceData/tree_regression_reference.json`: scikit-learn's
predictions and importances for `DecisionTreeRegressor` and `GradientBoostingRegressor`, one option at a time, on data
with ties, a constant feature, missing values and sample weights. A case is stored only when 25 random states give the
same answer, so no test depends on how scikit-learn breaks a tie between features.

```sh
python -m venv .venv-ref
.venv-ref/Scripts/pip install scikit-learn==1.10.0 numpy==2.5.5
.venv-ref/Scripts/python -I scripts/reference-fixtures/tree_regression.py
```

Its `released` entry holds models saved with the published AiDotNet 0.236.1 package (gzip, then base64) and what they
predicted there. The script keeps that entry as it is. This console program wrote it (net10.0, package reference
`AiDotNet` 0.236.1, output path as its argument):

```csharp
using System.Globalization;
using System.IO.Compression;
using System.Text.Json;
using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;

var x = new Matrix<double>(60, 2);
var target = new Vector<double>(60);
var two = new Vector<double>(60);
var three = new Vector<double>(60);
for (int i = 0; i < 60; i++)
{
    x[i, 0] = i % 13 * 0.5;
    x[i, 1] = i * 7 % 17 - 4;
    target[i] = 40 + 3 * x[i, 0] - x[i, 1] * x[i, 1] / 4 + i % 3;
    two[i] = target[i] > 42 ? 9 : 4;
    three[i] = target[i] > 46 ? 7 : target[i] > 40 ? 5 : 2;
}

var saved = new SortedDictionary<string, object>(StringComparer.Ordinal);
void Add(string name, AiDotNet.Interfaces.IFullModel<double, Matrix<double>, Vector<double>> model, Vector<double> y)
{
    model.Train(x, y);
    double[] expected = model.Predict(x).ToArray();
    using var packed = new MemoryStream();
    using (var zip = new GZipStream(packed, CompressionLevel.SmallestSize, leaveOpen: true)) zip.Write(model.Serialize());
    saved[name] = new { file = Convert.ToBase64String(packed.ToArray()), expected };
    Console.WriteLine($"{name} {packed.Length}");
}

// AdaBoost in that release could only be trained on the labels 0, 1, 2...
Add("AdaBoostClassifier", new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double> { NEstimators = 6, Seed = 1 }), new Vector<double>(three.Select(v => v > 6 ? 2.0 : v > 4 ? 1 : 0).ToArray()));
Add("GradientBoostingClassifier", new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { NEstimators = 4, Seed = 1 }), two);
Add("GradientBoostingClassifier/three classes", new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { NEstimators = 2, Seed = 1 }), three);
Add("DARTClassifier", new DARTClassifier<double>(new DARTClassifierOptions<double> { NumberOfIterations = 5, MaxDepth = 3, Seed = 1 }), two);
Add("NGBoostClassifier", new NGBoostClassifier<double>(new NGBoostClassifierOptions<double> { NumberOfIterations = 3, MaxDepth = 2, Seed = 1 }), three);
Add("HistGradientBoostingClassifier", new HistGradientBoostingClassifier<double>(nEstimators: 3, maxDepth: 3, minSamplesLeaf: 3), three);
Add("HistGradientBoostingRegression", new HistGradientBoostingRegression<double>(new HistGradientBoostingOptions { NumberOfIterations = 3, MaxDepth = 3, MinSamplesLeaf = 3, Seed = 1 }), target);
Add("NGBoostRegression", new NGBoostRegression<double>(new NGBoostRegressionOptions<double> { NumberOfIterations = 3, MaxDepth = 2, Seed = 1 }), target);
Add("M5ModelTree", new M5ModelTree<double>(new M5ModelTreeOptions { MaxDepth = 3 }), target);
Add("M5ModelTree/means", new M5ModelTree<double>(new M5ModelTreeOptions { MaxDepth = 3, UseLinearRegressionAtLeaves = false }), target);
Add("DecisionTreeRegression", new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 3, UseSoftTree = true }), target);
Add("RandomForestRegression", new RandomForestRegression<double>(new RandomForestRegressionOptions { NumberOfTrees = 3, MaxDepth = 3, Seed = 1 }), target);
Add("GradientBoostingRegression", new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { NumberOfTrees = 3, MaxDepth = 2, Seed = 1 }), target);
Add("QuantileRegressionForests", new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 2, MaxDepth = 2, Seed = 1 }), target);
Add("DeepSurv", new DeepSurv<double>(new DeepSurvOptions<double> { HiddenLayerSize = 2, NumHiddenLayers = 1, Epochs = 2, Seed = 1 }), target);
Add("DeepHit", new DeepHit<double>(new DeepHitOptions<double> { HiddenLayerSize = 2, NumSharedLayers = 1, NumCauseLayers = 1, Epochs = 2, Seed = 1 }), target);
Add("ExplainableBoostingMachineRegression", new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions { NumberOfOuterIterations = 20, MaxBins = 8, DetectInteractions = false, Seed = 1 }), target);
Add("ExplainableBoostingMachineRegression/pairs", new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions { NumberOfOuterIterations = 20, MaxBins = 8, Seed = 1 }), target);
Add("ExplainableBoostingClassifier", new ExplainableBoostingClassifier<double>(new ExplainableBoostingClassifierOptions<double> { MaxBins = 8, OuterBags = 2, InnerBags = 20, LearningRate = 0.1, MaxInteractions = 0, Seed = 1 }), two);
Add("ExplainableBoostingClassifier/pairs", new ExplainableBoostingClassifier<double>(new ExplainableBoostingClassifierOptions<double> { MaxBins = 8, OuterBags = 2, InnerBags = 20, LearningRate = 0.1, Seed = 1 }), two);
File.WriteAllText(args[0], JsonSerializer.Serialize(saved));
```

## Histogram gradient boosting, option by option

`hist_gradient_boosting.py` (which also needs lightgbm 4.7.0) writes
`tests/AiDotNet.Tests/IntegrationTests/Regression/ReferenceData/hist_gradient_boosting_reference.json`: scikit-learn's
raw scores for `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`, one option at a time, with missing
values, categories, ties, sample weights and constraints. Feature sampling and held-out rows are random, so for those it
stores the mean and spread of the error over 40 random states. It uses the same environment as the regression trees:

```sh
.venv-ref/Scripts/python -I scripts/reference-fixtures/hist_gradient_boosting.py
```

## Explainable boosting penalties

`explainable_boosting_penalties.py` needs `interpret-core==0.7.8` in an environment of its own. It prints the L1 and L2
tables of `tests/AiDotNet.Tests/UnitTests/Regression/ExplainableBoostingPenaltyTests.cs`:

```bash
.venv-interpret/Scripts/python -I scripts/reference-fixtures/explainable_boosting_penalties.py
```

## Beta and zero-inflated regression penalties

`statistical_regression_penalties.py` prints the L1 and L2 tables of
`tests/AiDotNet.Tests/UnitTests/Regression/StatisticalRegressionPenaltyTests.cs`: the minimum of the penalized negative
log-likelihood found with SciPy, compared with statsmodels' `fit_regularized` where that offers the same penalty. It uses
the environment of `regression.py`:

```bash
.venv/Scripts/python -I scripts/reference-fixtures/statistical_regression_penalties.py
```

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

## Prophet: `prophet_forecasts.py` and `country_holidays.py`

`prophet_forecasts.py` writes `prophet_reference.json` next to the file above, for `ProphetReferenceTests`: prophet 1.6.0 at the
maximum of its own posterior density (its optimiser stops a little before it), certified by Stan's log density and gradient, plus
the means and spreads of an MCMC run. `country_holidays.py` writes the holiday calendar that ships in the library
(`src/TimeSeries/Data/`) from the `holidays` package, with its licence.

```sh
pip install numpy==2.5.5 prophet==1.6.0 holidays==0.111
python scripts/reference-fixtures/prophet_forecasts.py
python scripts/reference-fixtures/country_holidays.py
```

To bring the holidays up to date, raise the pinned `holidays` version in both scripts, run both and commit the files.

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

## Decompositions

`decompositions.py` writes
`tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/decompositions.json`: hard
matrices (zero columns, low rank, repeated singular values, bad scaling, 1x1, wide, tall) with NumPy's
singular values, ranks in double and float, and least-squares solutions. It needs numpy 2.5.5.
A solution is stored as null when the condition number is 1e11 or more. Read by `SvdReferenceTests`.

## Time-series decompositions: `timeseries_decompositions.py`

Writes `tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/timeseries_decompositions.json`: five
generated series and their components by statsmodels `seasonal_decompose` and `STL` under several settings.
`ClassicalDecompositionReferenceTests` compares with them. It needs only numpy 2.5.5 and statsmodels 0.15.0:

```sh
.venv/Scripts/python -I scripts/reference-fixtures/timeseries_decompositions.py
```

`ssa.py` writes `ssa.json` beside it for `SSADecompositionTests`, with numpy 2.5.5 and pyts 0.14.2.
`wavelets.py` writes `wavelets.json` for `WaveletDecompositionTests`, with numpy 2.5.5 and PyWavelets 1.10.0.
`wavelet_functions.py` writes `wavelet_functions.json` for `WaveletFunctionReferenceTests`, with numpy 2.5.5, scipy 1.18.1 and
PyWavelets 1.10.0.
`hodrick_prescott.py` writes `hodrick_prescott.json` for `HodrickPrescottDecompositionTests`, with numpy 2.5.5 and
statsmodels 0.15.0.
`emd.py` writes `emd.json` for `EMDDecompositionTests`, with numpy 2.5.5, scipy 1.18.1 and EMD-signal 1.10.16.

## Scalers saved by a published release

`released_scalers/` writes
`tests/AiDotNet.Tests/IntegrationTests/Preprocessing/ReferenceData/released_scalers.json`: every scaler that release
0.236.1 could save, as that release wrote it, with its output. `TransformerPersistenceTests` loads those files, so a
change to the saved format that breaks existing files fails. It references the package, not this source tree:

```bash
cd scripts/reference-fixtures/released_scalers
dotnet run -c Release -- ../../../tests/AiDotNet.Tests/IntegrationTests/Preprocessing/ReferenceData/released_scalers.json
```
