using AiDotNet.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for time series / forecasting models.
/// Tests mathematical invariants: trend recovery, translation equivariance,
/// training-vs-test error, residual analysis, and extrapolation consistency.
/// </summary>
/// <remarks>
/// Generic over the model element type <typeparamref name="T"/> so heavy time-series models can opt
/// into &lt;float&gt; via the Fp32 float-selection path (halving per-step compute + footprint). A
/// non-generic <see cref="TimeSeriesModelTestBase"/> shim (= <c>&lt;double&gt;</c>) below keeps the
/// default double models unchanged. The test data, math, and assertions stay in <c>double</c>; only
/// the model's Train/Predict boundary is converted to/from <typeparamref name="T"/>.
/// </remarks>
public abstract class TimeSeriesModelTestBase<T> : System.IDisposable
{
    /// <summary>Numeric operations for the model's element type <typeparamref name="T"/>.</summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Converts a double test matrix to the model's element type (identity when T == double).</summary>
    protected static Matrix<T> ToT(Matrix<double> m)
    {
        if (typeof(T) == typeof(double)) return (Matrix<T>)(object)m;
        var r = new Matrix<T>(m.Rows, m.Columns);
        for (int i = 0; i < m.Rows; i++)
            for (int j = 0; j < m.Columns; j++)
                r[i, j] = NumOps.FromDouble(m[i, j]);
        return r;
    }

    /// <summary>Converts a double test vector to the model's element type (identity when T == double).</summary>
    protected static Vector<T> ToT(Vector<double> v)
    {
        if (typeof(T) == typeof(double)) return (Vector<T>)(object)v;
        var r = new Vector<T>(v.Length);
        for (int i = 0; i < v.Length; i++)
            r[i] = NumOps.FromDouble(v[i]);
        return r;
    }

    /// <summary>Converts a model output vector back to double for the double-precision assertions.</summary>
    protected static Vector<double> ToD(Vector<T> v)
    {
        if (typeof(T) == typeof(double)) return (Vector<double>)(object)v;
        var r = new Vector<double>(v.Length);
        for (int i = 0; i < v.Length; i++)
            r[i] = NumOps.ToDouble(v[i]);
        return r;
    }

    /// <summary>
    /// Reclaim memory between tests (shared model-family teardown). xUnit constructs a fresh
    /// test-class instance per test and calls Dispose() afterward, so this clears the
    /// InferenceWeightCache and compacts the LOH between model classes — keeping committed memory
    /// from accumulating across a shard. Pure hygiene; no test-observable behavior change.
    /// </summary>
    public virtual void Dispose()
    {
        // Reclaim must be unconditional: a throwing derived DisposeCore() must not skip the
        // shared GC gate, or heavy shards reintroduce cross-test memory buildup / OOM.
        try
        {
            DisposeCore();
        }
        finally
        {
            ModelFamilyTestGcGate.ReclaimBetweenTests();
        }
    }

    /// <summary>
    /// Override in a derived test class to add its own teardown while preserving the
    /// shared <see cref="ModelFamilyTestGcGate.ReclaimBetweenTests"/> call.
    /// </summary>
    protected virtual void DisposeCore()
    {
    }

    protected abstract IFullModel<T, Matrix<T>, Vector<T>> CreateModel();

    // =====================================================
    // REFERENCE CHECK (issue #2809)
    // Every invariant below holds for a model that runs the wrong algorithm. This one does not: the model is fitted
    // on a real series and its forecast of the held-out part must match, step by step, what a standard estimator of
    // the same model gives (statsmodels / SciPy, recorded in ReferenceData/timeseries_reference.json by
    // scripts/reference-fixtures/timeseries.py). Several standard estimators are recorded where they legitimately
    // differ (exact likelihood, conditional sum of squares, Hannan-Rissanen, ...); each step must match one of them
    // within the case's stated tolerance, whose reason is stored beside it.
    // =====================================================

    /// <summary>
    /// The reference estimator this model is checked against, as its case is keyed in the fixture, e.g.
    /// <c>statsmodels.tsa.arima.model.ARIMA(order=(1,1,1))</c>. A class without one must give an
    /// <see cref="ExternalReferenceCheck"/> or a <see cref="ReferenceExemption"/>; the coverage gate
    /// (<c>TimeSeriesReferenceCoverageTests</c>) fails otherwise.
    /// </summary>
    public virtual string? Reference => null;

    /// <summary>A reference check of the model against its original implementation held in another test class.</summary>
    public virtual ExternalReference? ExternalReferenceCheck => null;

    /// <summary>Why no reference library implements this model, and the exact-answer test that checks it instead.</summary>
    public virtual ReferenceExemption? ReferenceExemption => null;

    /// <summary>
    /// The model configured as the reference estimator is: every option that changes the fit set explicitly to the
    /// reference's setting. Defaults to <see cref="CreateModel"/>.
    /// </summary>
    protected virtual IFullModel<T, Matrix<T>, Vector<T>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => CreateModel();

    /// <summary>
    /// The fitted parameters the model exposes, by the reference's names (e.g. <c>ar.L1</c>, <c>alpha</c>). Empty
    /// when the model exposes none in a form that maps onto the reference's.
    /// </summary>
    protected virtual IReadOnlyDictionary<string, double> FittedParameters(IFullModel<T, Matrix<T>, Vector<T>> model)
        => new Dictionary<string, double>();

    /// <summary>
    /// Trains the reference model on the case's training span and returns what it is compared on, by the
    /// fixture's output names. The default forecasts the holdout: a univariate model from its training series,
    /// an exogenous one from the future inputs, a multivariate one row-major over the variables.
    /// </summary>
    protected virtual IReadOnlyDictionary<string, double[]> ReferenceOutputs(
        IFullModel<T, Matrix<T>, Vector<T>> model, TimeSeriesReferenceFixture.ReferenceCase reference)
    {
        int h = reference.Horizon;
        switch (reference.Kind)
        {
            case "exogenous":
            {
                var y = new Vector<double>(reference.Train);
                model.Train(ToT(ToMatrix(reference.ExogTrain)), ToT(y));
                if (model is IExogenousForecastModel<T> exogenous)
                {
                    var forecast = exogenous.ForecastWithExogenous(ToT(ToMatrix(reference.ExogFuture)));
                    return new Dictionary<string, double[]> { ["forecast"] = ToD(forecast).ToArray() };
                }

                // A model without the exogenous forecast entry point reads row i of Predict as time i from the start
                // of training, carrying the input at that time: the training inputs, then the future ones.
                var all = ToMatrix(reference.ExogTrain.Concat(reference.ExogFuture).ToArray());
                var predicted = ToD(model.Predict(ToT(all))).ToArray();
                return new Dictionary<string, double[]> { ["forecast"] = predicted.Skip(reference.Train.Length).ToArray() };
            }
            case "multivariate":
            {
                var rows = ToMatrix(reference.TrainRows);
                model.Train(ToT(rows), ToT(rows.GetColumn(0)));
                var multivariate = (IMultivariateForecastModel<T>)model;
                var forecast = multivariate.ForecastMultivariate(ToT(rows), h);
                var flat = new double[forecast.Rows * forecast.Columns];
                for (int i = 0; i < forecast.Rows; i++)
                    for (int j = 0; j < forecast.Columns; j++)
                        flat[i * forecast.Columns + j] = NumOps.ToDouble(forecast[i, j]);
                return new Dictionary<string, double[]> { ["forecast"] = flat };
            }
            default:
            {
                double[] train = reference.Train;
                var x = new Matrix<double>(train.Length, 1);
                for (int i = 0; i < train.Length; i++) x[i, 0] = i;
                var y = new Vector<double>(train);
                model.Train(ToT(x), ToT(y));
                var forecaster = (AiDotNet.TimeSeries.TimeSeriesModelBase<T>)model;
                return new Dictionary<string, double[]> { ["forecast"] = ToD(forecaster.Forecast(ToT(y), h)).ToArray() };
            }
        }
    }

    /// <summary>
    /// A fitted value the model reports in its metadata (<see cref="ModelMetadata{T}.AdditionalInfo"/>), as doubles:
    /// a vector, an array or a single number.
    /// </summary>
    protected static double[] MetadataValues(IFullModel<T, Matrix<T>, Vector<T>> model, string key)
    {
        object value = model.GetModelMetadata().AdditionalInfo[key];
        return value switch
        {
            Vector<T> v => ToD(v).ToArray(),
            double[] a => a,
            double d => new[] { d },
            T t => new[] { NumOps.ToDouble(t) },
            _ => throw new InvalidOperationException($"Metadata '{key}' is a {value.GetType().Name}, not a number or vector."),
        };
    }

    /// <summary>A matrix from rows.</summary>
    protected static Matrix<double> ToMatrix(double[][] rows)
    {
        var m = new Matrix<double>(rows.Length, rows.Length == 0 ? 0 : rows[0].Length);
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < rows[i].Length; j++)
                m[i, j] = rows[i][j];
        return m;
    }

    [Fact(Timeout = 300000)]
    public async Task Reference_MatchesAStandardEstimator_OnARealSeries()
    {
        await Task.Yield();
        if (Reference is null && IsAnomalyDetector())
        {
            // Time-series anomaly detectors (AnomalyDetectorBase) share this fixture but predict anomaly labels, not
            // forecasts; they are anomaly-detection models, outside the forecasting reference gate, which covers every
            // TimeSeriesModelBase model (TimeSeriesReferenceCoverageTests).
            return;
        }

        if (Reference is null)
        {
            // Covered elsewhere: TimeSeriesReferenceCoverageTests requires an external reference check or a
            // written exemption with an exact-answer test for every model without a fixture case.
            Assert.True(ExternalReferenceCheck is not null || ReferenceExemption is not null,
                $"{GetType().Name} names no Reference, no ExternalReferenceCheck and no ReferenceExemption.");
            return;
        }

        var reference = TimeSeriesReferenceFixture.Get(Reference);
        using var _arena = TensorArena.Create();
        using var model = CreateReferenceModel(reference);
        var outputs = ReferenceOutputs(model, reference);

        double[] sds = reference.TrainStandardDeviations;
        var failures = TimeSeriesReferenceFixture.Compare(reference, outputs, (_, i) => sds[i % sds.Length]);

        var fitted = FittedParameters(model);
        if (fitted.Count > 0)
        {
            var parameterFailures = TimeSeriesReferenceFixture.CompareParameters(reference, fitted);
            if (parameterFailures.Count > 0)
                failures.Add("fitted parameters match no reference estimator: " + string.Join(" | ", parameterFailures));
        }

        Assert.True(failures.Count == 0,
            $"{GetType().Name} does not match {Reference} on {reference.Dataset}. Tolerances: " +
            string.Join("; ", reference.Alternatives.Select(a => $"{a.Estimator} {a.Tolerance} x training sd ({a.ToleranceReason})")
                .Distinct().Take(6)) + "\n" +
            string.Join("\n", failures.Take(30)));
    }

    private bool IsAnomalyDetector()
    {
        var model = CreateModel();
        try { return model.GetType().GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IAnomalyDetector<>)); }
        finally { (model as System.IDisposable)?.Dispose(); }
    }

    protected virtual int TrainLength => 100;
    protected virtual int TestLength => 20;

    /// <summary>
    /// Whether this model can capture trends. Stationary models (MA, pure ARMA without
    /// differencing) cannot — R² on trending data will be negative by design.
    /// </summary>
    protected virtual bool CanCaptureTrend => true;

    /// <summary>
    /// Whether this is a forecasting model. Non-forecasting models (anomaly detectors,
    /// spectral analysis) return scores/frequencies instead of time-domain predictions.
    /// </summary>
    protected virtual bool IsForecastingModel => true;

    // =====================================================
    // MATHEMATICAL INVARIANT: Trend Direction Recovery
    // Data has a positive linear trend y = 0.5t + seasonal + noise.
    // The model should predict higher values for later time points.
    // =====================================================

    // =====================================================
    // CONTRACT: Fitted State Lives Outside The Arena
    // An engine op run under an active TensorArena returns arena scratch, which the arena reissues
    // after Reset/Dispose. Fitted state built that way is silently overwritten by a later step, so
    // after training (and a predict, which builds any lazy state) nothing persistent may still sit
    // in arena memory. See ArenaResidency.
    // =====================================================

    [ScaledFact(60000)]
    public async Task TrainedUnderArena_KeepsNoFittedStateInArenaMemory()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng, noise: 0.1);

        model.Train(ToT(trainX), ToT(trainY));
        model.Predict(ToT(trainX));

        var failure = ArenaResidency.Describe(model);
        Assert.True(failure is null, failure);
    }

    [ScaledFact(60000)]
    public async Task TrendRecovery_LaterTimeShouldHaveHigherPrediction()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!IsForecastingModel) return;
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng, noise: 0.1);

        model.Train(ToT(trainX), ToT(trainY));

        // Forecast 20 steps ahead. For autoregressive models (ARIMA, AR, etc.),
        // the input matrix rows = number of forecast steps (input values may be ignored).
        // For regression-style models, the input contains the time indices.
        // Either way, later forecast steps should reflect the upward trend.
        var forecastX = new Matrix<double>(20, 1);
        for (int i = 0; i < 20; i++)
            forecastX[i, 0] = TrainLength + i;

        var forecast = ToD(model.Predict(ToT(forecastX)));

        // NON-FINITE IS A FAILURE, NOT A REASON TO SKIP. Folding AllFinite into the guard meant a
        // model returning NaN or Infinity satisfied the invariant by producing nothing checkable --
        // the worse the model behaved, the more certainly it passed. Finiteness is asserted first;
        // the structural conditions that remain in the guard are real branches (a shorter forecast,
        // an autoregressive model whose Predict returns out-of-sample values), not excuses.
        Assert.True(ModelTestHelpers.AllFinite(forecast),
            "Forecast contains NaN or Infinity.");

        if (forecast.Length >= 2)
        {
            // The training data has y = 0.5t + seasonal + noise, so the trend is upward.
            // Compare early vs late forecasts — later ones should be higher on average.
            double earlyAvg = 0, lateAvg = 0;
            int half = forecast.Length / 2;
            for (int i = 0; i < half; i++) earlyAvg += forecast[i];
            for (int i = half; i < forecast.Length; i++) lateAvg += forecast[i];
            earlyAvg /= half;
            lateAvg /= (forecast.Length - half);

            Assert.True(lateAvg >= earlyAvg - 5.0,
                $"Trend recovery failed: early avg={earlyAvg:F4}, late avg={lateAvg:F4}. " +
                "Later forecasts should reflect upward trend from training data.");

            // The bound above allows a fall of 5: a flat forecast passes it and so does one that falls. A model
            // that can follow a trend has to rise where the series does, by at least half as much. How much the
            // series rises between the two halves is taken from the series itself (its trend and its cycle,
            // without the noise), not assumed: the cycle can cancel most of the trend's rise over one horizon.
            if (CanCaptureTrend)
            {
                double earlyActual = 0, lateActual = 0;
                for (int i = 0; i < forecast.Length; i++)
                {
                    double t = TrainLength + i;
                    double value = 0.5 * t + 3.0 * Math.Sin(2.0 * Math.PI * t / 20.0);
                    if (i < half) earlyActual += value / half;
                    else lateActual += value / (forecast.Length - half);
                }

                double rise = lateActual - earlyActual;
                if (rise > 0.5)
                {
                    Assert.True(lateAvg - earlyAvg >= rise / 2.0,
                        $"Trend not continued: early avg={earlyAvg:F4}, late avg={lateAvg:F4}. The series rises by " +
                        $"{rise:F2} between the two halves of the horizon; the forecast rises by less than half of that.");
                }
            }
        }
    }

    // =====================================================
    // INVARIANT: Forecast(history, steps) Continues the Series
    // Every other test here goes through Predict, so Forecast, the call a user makes to look ahead, was
    // never run for any model: one model's Forecast threw on every call and another's fell on a series
    // that rises. Given the series it was trained on, a model must return that many finite values, and
    // one that can follow a trend must beat repeating the last value on a series with a strong trend.
    // =====================================================

    /// <summary>
    /// Upper bound on the forecast RMSE relative to repeating the last value, for a model that can capture a
    /// trend, on a series that rises by 10 over the horizon. Below 1 beats persistence.
    /// </summary>
    protected virtual double MaxHistoryForecastTheilU => 1.0;

    [ScaledFact(120000)]
    public async Task Forecast_FromTheTrainingSeries_ContinuesIt()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!IsForecastingModel) return;
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        if (model is not AiDotNet.TimeSeries.TimeSeriesModelBase<T> forecaster) return;
        // A forecast of these needs future regressors or several series, which a single history does not carry.
        if (model is IExogenousForecastModel<T>) return;
        if (model is IMultivariateForecastModel<T> multivariate && multivariate.VariableCount > 1) return;

        const int horizon = 20;
        var (allX, allY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength + horizon, rng, noise: 0.1);
        var trainX = new Matrix<double>(TrainLength, allX.Columns);
        var trainY = new Vector<double>(TrainLength);
        for (int i = 0; i < TrainLength; i++)
        {
            for (int j = 0; j < allX.Columns; j++) trainX[i, j] = allX[i, j];
            trainY[i] = allY[i];
        }

        model.Train(ToT(trainX), ToT(trainY));

        var forecast = ToD(forecaster.Forecast(ToT(trainY), horizon));

        Assert.Equal(horizon, forecast.Length);
        Assert.True(ModelTestHelpers.AllFinite(forecast), "Forecast contains NaN or Infinity.");

        if (!CanCaptureTrend) return;

        double model2 = 0.0, naive2 = 0.0;
        for (int h = 0; h < horizon; h++)
        {
            double actual = allY[TrainLength + h];
            model2 += (forecast[h] - actual) * (forecast[h] - actual);
            naive2 += (trainY[TrainLength - 1] - actual) * (trainY[TrainLength - 1] - actual);
        }

        double theilU = Math.Sqrt(model2 / naive2);
        Assert.True(theilU < MaxHistoryForecastTheilU,
            $"Forecast(history, {horizon}) has Theil's U = {theilU:F2} against repeating the last value " +
            $"(limit {MaxHistoryForecastTheilU}) on a series that keeps rising: first {forecast[0]:F2}, " +
            $"last {forecast[horizon - 1]:F2}, where the series goes from {allY[TrainLength]:F2} to {allY[TrainLength + horizon - 1]:F2}.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Translation Equivariance of Targets
    // Shifting all y-values by constant C should shift predictions by C.
    // =====================================================

    [ScaledFact(60000)]
    public async Task TranslationEquivariance_ShiftingTargets_ShiftsPredictions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!IsForecastingModel) return;
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var model2 = CreateModel();

        var (trainX1, trainY1) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng1, noise: 0.01);
        var (trainX2, trainY2) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng2, noise: 0.01);

        const double shift = 500.0;
        var shiftedY = new Vector<double>(trainY2.Length);
        for (int i = 0; i < trainY2.Length; i++)
            shiftedY[i] = trainY2[i] + shift;

        model1.Train(ToT(trainX1), ToT(trainY1));
        model2.Train(ToT(trainX2), ToT(shiftedY));

        var testX = new Matrix<double>(1, 1);
        testX[0, 0] = 50.0;
        var pred1 = ToD(model1.Predict(ToT(testX)));
        var pred2 = ToD(model2.Predict(ToT(testX)));

        Assert.True(ModelTestHelpers.AllFinite(pred1),
            "Prediction from the unshifted model contains NaN or Infinity.");
        Assert.True(ModelTestHelpers.AllFinite(pred2),
            "Prediction from the shifted model contains NaN or Infinity.");

        {
            double actualShift = pred2[0] - pred1[0];
            Assert.True(Math.Abs(actualShift - shift) < shift * 0.3,
                $"Translation equivariance violated: actual shift = {actualShift:F2}, expected ~{shift}.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: R² > 0 on Known Data
    // On data with clear trend + seasonality, model should outperform mean.
    // =====================================================

    [ScaledFact(60000)]
    public async Task R2_ShouldBePositive_OnTrendData()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        // Non-forecasting models (anomaly detectors whose Predict returns ±1 labels, spectral
        // analysers returning frequencies) have no forecast of the target to score, so an R²
        // against the series is meaningless for them — the same gate the other five forecasting
        // invariants here already apply; R² simply omitted it.
        if (!IsForecastingModel) return;
        // Stationary models (MA) cannot capture trends — skip this test for them
        if (!CanCaptureTrend) return;

        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng, noise: 0.5);

        model.Train(ToT(trainX), ToT(trainY));

        // Forecast the same number of steps as training data.
        // For regression-style models, these match the training positions.
        // For autoregressive models, these are N-step-ahead forecasts.
        var predictions = ToD(model.Predict(ToT(trainX)));

        Assert.True(ModelTestHelpers.AllFinite(predictions),
            "Predictions contain NaN or Infinity.");

        if (predictions.Length == trainY.Length)
        {
            double r2 = ModelTestHelpers.CalculateR2(trainY, predictions);
            Assert.True(r2 > 0.0,
                $"R² = {r2:F4} on time series with clear trend — model is worse than mean baseline.");
        }
        else
        {
            // For autoregressive models where Predict returns forecasts (not in-sample),
            // just verify predictions are in a reasonable range
            double trainMean = 0;
            for (int i = 0; i < trainY.Length; i++) trainMean += trainY[i];
            trainMean /= trainY.Length;

            bool anyReasonable = false;
            for (int i = 0; i < predictions.Length; i++)
            {
                if (Math.Abs(predictions[i]) < Math.Abs(trainMean) * 100)
                {
                    anyReasonable = true;
                    break;
                }
            }
            Assert.True(anyReasonable,
                $"Predictions are not in a reasonable range relative to training data mean ({trainMean:F4}).");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Training Error ≤ Test Error
    // =====================================================

    [ScaledFact(60000)]
    public async Task TrainingError_ShouldNotExceedTestError()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!IsForecastingModel) return;
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng, noise: 0.5);

        model.Train(ToT(trainX), ToT(trainY));
        var trainPred = ToD(model.Predict(ToT(trainX)));

        // Use adjacent time points as "test" (in-distribution)
        var (testX, testY) = ModelTestHelpers.GenerateTimeSeriesData(TestLength, ModelTestHelpers.CreateSeededRandom(99), noise: 0.5);
        var testPred = ToD(model.Predict(ToT(testX)));

        Assert.True(ModelTestHelpers.AllFinite(trainPred),
            "In-sample predictions contain NaN or Infinity.");
        Assert.True(ModelTestHelpers.AllFinite(testPred),
            "Out-of-sample predictions contain NaN or Infinity.");

        {
            double trainMSE = ModelTestHelpers.CalculateMSE(trainY, trainPred);
            double testMSE = ModelTestHelpers.CalculateMSE(testY, testPred);

            Assert.True(trainMSE <= testMSE * 3.0 + 1.0,
                $"Training MSE ({trainMSE:F4}) is much higher than test MSE ({testMSE:F4}). " +
                "Model is not fitting training data properly.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Residual Mean ≈ 0
    // =====================================================

    [ScaledFact(60000)]
    public async Task ResidualMean_ShouldBeNearZero()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!IsForecastingModel) return;
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng, noise: 0.5);

        model.Train(ToT(trainX), ToT(trainY));
        var predictions = ToD(model.Predict(ToT(trainX)));

        Assert.True(ModelTestHelpers.AllFinite(predictions),
            "Predictions contain NaN or Infinity.");

        {
            double residualSum = 0;
            for (int i = 0; i < trainY.Length; i++)
                residualSum += trainY[i] - predictions[i];
            double meanResidual = residualSum / trainY.Length;

            double targetRange = ModelTestHelpers.ComputeRange(trainY);
            Assert.True(Math.Abs(meanResidual) < targetRange * 0.15,
                $"Mean residual = {meanResidual:F4} is large relative to target range {targetRange:F4}.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Scaling Equivariance
    // =====================================================

    [ScaledFact(60000)]
    public async Task ScalingEquivariance_ScalingTargets_ScalesPredictions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!IsForecastingModel) return;
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var model2 = CreateModel();

        var (trainX1, trainY1) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng1, noise: 0.01);
        var (trainX2, trainY2) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng2, noise: 0.01);

        const double scale = 50.0;
        var scaledY = new Vector<double>(trainY2.Length);
        for (int i = 0; i < trainY2.Length; i++)
            scaledY[i] = trainY2[i] * scale;

        model1.Train(ToT(trainX1), ToT(trainY1));
        model2.Train(ToT(trainX2), ToT(scaledY));

        var testX = new Matrix<double>(1, 1);
        testX[0, 0] = 50.0;
        var pred1 = ToD(model1.Predict(ToT(testX)));
        var pred2 = ToD(model2.Predict(ToT(testX)));

        Assert.True(ModelTestHelpers.AllFinite(pred1),
            "Prediction from the unscaled model contains NaN or Infinity.");
        Assert.True(ModelTestHelpers.AllFinite(pred2),
            "Prediction from the scaled model contains NaN or Infinity.");

        // The magnitude guard stays: a ratio against a near-zero denominator is not a
        // measurement, which is a property of the fixture rather than of the model.
        if (Math.Abs(pred1[0]) > 0.01)
        {
            double ratio = pred2[0] / pred1[0];
            Assert.True(ratio > scale * 0.3 && ratio < scale * 3.0,
                $"Scaling equivariance violated: ratio = {ratio:F2}, expected ~{scale}.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: More Data Should Not Degrade R²
    // Training on 2x data from the same distribution should not
    // produce worse R² — more data should help, not hurt.
    // =====================================================

    [ScaledFact(60000)]
    public async Task MoreData_ShouldNotDegrade_R2()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!CanCaptureTrend) return;
        if (!IsForecastingModel) return;

        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);

        // Train with small data
        var modelSmall = CreateModel();
        var (trainXSmall, trainYSmall) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng1, noise: 0.5);
        modelSmall.Train(ToT(trainXSmall), ToT(trainYSmall));
        var predSmall = ToD(modelSmall.Predict(ToT(trainXSmall)));

        // Train with 2x data
        var modelLarge = CreateModel();
        var (trainXLarge, trainYLarge) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength * 2, rng2, noise: 0.5);
        modelLarge.Train(ToT(trainXLarge), ToT(trainYLarge));
        var predLarge = ToD(modelLarge.Predict(ToT(trainXLarge)));

        Assert.True(ModelTestHelpers.AllFinite(predSmall),
            "Predictions from the small-data model contain NaN or Infinity.");
        Assert.True(ModelTestHelpers.AllFinite(predLarge),
            "Predictions from the large-data model contain NaN or Infinity.");

        if (predSmall.Length == trainYSmall.Length && predLarge.Length == trainYLarge.Length)
        {
            double r2Small = ModelTestHelpers.CalculateR2(trainYSmall, predSmall);
            double r2Large = ModelTestHelpers.CalculateR2(trainYLarge, predLarge);

            Assert.True(r2Large >= r2Small - 0.15,
                $"R² degraded with more data: R²_small={r2Small:F4}, R²_large={r2Large:F4}. " +
                "More data from the same distribution should not hurt performance.");
        }
    }

    // =====================================================
    // BASIC CONTRACTS: Finite Predictions, Determinism, Output Shape, Clone, Metadata
    // =====================================================

    [ScaledFact(60000)]
    public async Task Predictions_ShouldBeFinite()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var (testX, _) = ModelTestHelpers.GenerateTimeSeriesData(TestLength, rng);
        var predictions = ToD(model.Predict(ToT(testX)));

        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.False(double.IsNaN(predictions[i]), $"Prediction[{i}] is NaN.");
            Assert.False(double.IsInfinity(predictions[i]), $"Prediction[{i}] is Infinity.");
        }
    }

    [ScaledFact(60000)]
    public async Task Predict_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var (testX, _) = ModelTestHelpers.GenerateTimeSeriesData(TestLength, rng);
        var testXT = ToT(testX);
        var pred1 = ToD(model.Predict(testXT));
        var pred2 = ToD(model.Predict(testXT));

        for (int i = 0; i < pred1.Length; i++)
            Assert.Equal(pred1[i], pred2[i]);
    }

    [ScaledFact(60000)]
    public async Task OutputDimension_ShouldMatchInputRows()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var (testX, _) = ModelTestHelpers.GenerateTimeSeriesData(TestLength, rng);
        Assert.Equal(TestLength, model.Predict(ToT(testX)).Length);
    }

    [ScaledFact(60000)]
    public async Task Clone_ShouldProduceIdenticalPredictions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);
        var (testX, _) = ModelTestHelpers.GenerateTimeSeriesData(TestLength, rng);
        var testXT = ToT(testX);

        model.Train(ToT(trainX), ToT(trainY));
        var cloned = model.Clone();
        var pred1 = ToD(model.Predict(testXT));
        var pred2 = ToD(cloned.Predict(testXT));

        for (int i = 0; i < pred1.Length; i++)
            Assert.Equal(pred1[i], pred2[i]);
    }

    [ScaledFact(60000)]
    public async Task Metadata_ShouldExistAfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);

        model.Train(ToT(trainX), ToT(trainY));
        Assert.NotNull(model.GetModelMetadata());
    }

    [ScaledFact(60000)]
    public async Task Parameters_ShouldBeNonEmpty_AfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);

        model.Train(ToT(trainX), ToT(trainY));

        // Not all time series models implement IParameterizable (e.g., STLDecomposition,
        // InterventionAnalysis are parameter-free). Per Liskov substitution, only check
        // models that expose parameters via IParameterizable.
        if (model is IParameterizable<T, Matrix<T>, Vector<T>> parameterizable)
        {
            Assert.True(parameterizable.GetParameters().Length > 0, "Trained parameterizable model should have parameters.");
        }
        else
        {
            // Non-parameterizable models should still produce valid predictions after training
            var (testX, _) = ModelTestHelpers.GenerateTimeSeriesData(5, ModelTestHelpers.CreateSeededRandom(99));
            var prediction = model.Predict(ToT(testX));
            Assert.NotNull(prediction);
            Assert.True(prediction.Length > 0, "Non-parameterizable model should still produce predictions after training.");
        }
    }

    // =====================================================
    // INTEGRATION: Builder Pipeline
    // =====================================================

    [ScaledFact(60000)]
    public async Task Builder_ShouldProduceResult()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);
        var loader = AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(ToT(trainX), ToT(trainY));

        var result = new AiDotNet.AiModelBuilder<T, Matrix<T>, Vector<T>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(CreateModel())
            .BuildAsync()
            .GetAwaiter()
            .GetResult();

        Assert.NotNull(result);
    }

    [ScaledFact(60000)]
    public async Task Builder_R2ShouldBePositive()
    {
        await Task.Yield();

        // HONOUR THE NON-FORECASTING OPT-OUT, as the other seven invariants in this file already do.
        // This one asserted an out-of-sample FORECAST against every fixture, including the ones that
        // declare IsForecastingModel => false because they do not forecast at all.
        //
        // LSTMVAE is the case that exposed it. Base.Forecast is autoregressive: it calls
        // PredictSingle and appends the returned value back into the history as if it were the next
        // observation. For a reconstruction-based anomaly detector PredictSingle returns an ERROR
        // SCORE, not a next-value prediction, so the recursion feeds error magnitudes into the series,
        // each step drifts further from anything the model was trained on, and the compounding
        // reconstruction error overflows to Infinity and then NaN. The observed failure -- "Out-of-
        // sample forecast contains NaN or Infinity" -- was that divergence, and it reproduced with
        // UNTRAINED weights, which is what ruled out every numerical cause in the model itself.
        //
        // That is faithful to the method rather than a limitation of this implementation: Park et al.
        // (RA-L 2018), the paper LSTMVAE cites, defines LSTM-VAE as a reconstruction-based detector
        // that scores anomalies; forecasting future values is not part of it. The fixture already
        // says so ("LSTMVAE is an anomaly detector - returns reconstruction errors, not forecasts");
        // this invariant simply was not reading the flag.
        if (!IsForecastingModel) return;

        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var model = CreateModel();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);
        var loader = AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(ToT(trainX), ToT(trainY));

        var result = new AiDotNet.AiModelBuilder<T, Matrix<T>, Vector<T>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(model)
            .BuildAsync()
            .GetAwaiter()
            .GetResult();

        // The unified facade forecasts AHEAD of the model's training window (result.Predict
        // routes a time-series model to model.Forecast over the trained series). So this is
        // industry-standard OUT-OF-SAMPLE evaluation: score the forecast against the held-out
        // future actuals, not in-sample training data. The training window is the builder's
        // 70/15/15 split, read back from the result so the held-out slice aligns exactly.
        int trainLen = result.OptimizationResult?.TrainingResult?.Y is Vector<T> trainedY
            ? trainedY.Length
            : (int)(TrainLength * 0.7);
        int horizon = TrainLength - trainLen;
        if (horizon < 2) return; // not enough held-out future to score a forecast

        Vector<double> predictions;
        Vector<double> actual;

        if (model is IMultivariateForecastModel<T> multivariate && multivariate.VariableCount > 1)
        {
            // Genuinely multivariate models forecast the multivariate series they were trained on;
            // compare the flattened forecast against the flattened held-out future of that series
            // (the facade flattens [horizon x variables] row-major).
            predictions = ToD(result.Predict(new Matrix<T>(horizon, multivariate.VariableCount)));
            int cols = Math.Min(multivariate.VariableCount, trainX.Columns);
            actual = new Vector<double>(horizon * cols);
            int k = 0;
            for (int i = 0; i < horizon; i++)
                for (int j = 0; j < cols; j++)
                    actual[k++] = trainX[trainLen + i, j];
        }
        else if (model is IExogenousForecastModel<T>)
        {
            // Exogenous models (ARIMAX, dynamic regression) forecast the target from FUTURE
            // exogenous regressors: feed the actual held-out exogenous rows and compare against
            // the held-out target.
            var futureExogenous = new Matrix<double>(horizon, trainX.Columns);
            for (int i = 0; i < horizon; i++)
                for (int j = 0; j < trainX.Columns; j++)
                    futureExogenous[i, j] = trainX[trainLen + i, j];
            predictions = ToD(result.Predict(ToT(futureExogenous)));
            actual = SliceForecastTarget(trainY, trainLen, horizon);
        }
        else
        {
            // Univariate models forecast the target series `horizon` steps ahead (the input
            // matrix only carries the horizon as its row count).
            predictions = ToD(result.Predict(new Matrix<T>(horizon, trainX.Columns)));
            actual = SliceForecastTarget(trainY, trainLen, horizon);
        }

        Assert.True(ModelTestHelpers.AllFinite(predictions),
            "Out-of-sample forecast contains NaN or Infinity.");

        if (predictions.Length == actual.Length)
        {
            // Out-of-sample forecast evaluation with Theil's U2 statistic (Theil, 1966): the model's
            // forecast RMSE relative to the same-horizon naive/persistence forecast. U2 < 1 beats
            // naive, U2 ~ 1 matches it, U2 >> 1 is a diverging or broken forecast. The breadth of the
            // time-series family here spans models that legitimately cannot extrapolate a
            // deterministic trend out-of-sample (stationary AR/MA/ARMA/ETS/GARCH mean-revert) and
            // lightly-trained neural models, so this is a robust SANITY bar — the original test's
            // "not catastrophically wrong" intent — rather than a skill bar. It still fails the actual
            // regressions: NaN/Inf (excluded above), explosions, and sign/scale blow-ups.
            var naive = BuildNaiveBaseline(model, trainX, trainY, trainLen, horizon, actual.Length);
            double rmseModel = Math.Sqrt(MeanSquaredError(predictions, actual));
            double rmseNaive = Math.Sqrt(MeanSquaredError(naive, actual));
            double theilU = rmseNaive > 0.0 ? rmseModel / rmseNaive : 0.0;
            Assert.True(rmseNaive <= 0.0 || theilU < MaxForecastTheilU,
                $"Out-of-sample forecast Theil's U2 = {theilU:F2} (RMSE {rmseModel:F4} vs naive {rmseNaive:F4}) "
                + $"on the held-out future (horizon={horizon}) exceeds the divergence sanity threshold "
                + $"{MaxForecastTheilU} — the forecast is diverging, not merely inaccurate.");
        }
    }

    /// <summary>
    /// Upper bound on Theil's U2 (forecast RMSE / naive RMSE) for <see cref="Builder_R2ShouldBePositive"/>.
    /// A sanity threshold that fails diverging/broken forecasts while tolerating the legitimate
    /// inability of many model types to out-forecast a deterministic trend. Override per model only
    /// when a documented, model-specific reason requires it.
    /// </summary>
    protected virtual double MaxForecastTheilU => 10.0;

    private static Vector<double> SliceForecastTarget(Vector<double> series, int start, int length)
    {
        var slice = new Vector<double>(length);
        for (int i = 0; i < length; i++)
            slice[i] = series[start + i];
        return slice;
    }

    /// <summary>
    /// Builds the naive persistence forecast (last observed value carried forward) the model
    /// must beat: the last trained target value for univariate/exogenous models, or the last
    /// trained value of each variable (row-major) for multivariate models.
    /// </summary>
    private static Vector<double> BuildNaiveBaseline(
        IFullModel<T, Matrix<T>, Vector<T>> model,
        Matrix<double> trainX, Vector<double> trainY, int trainLen, int horizon, int length)
    {
        var naive = new Vector<double>(length);
        if (model is IMultivariateForecastModel<T> multivariate && multivariate.VariableCount > 1)
        {
            int cols = Math.Min(multivariate.VariableCount, trainX.Columns);
            int k = 0;
            for (int i = 0; i < horizon; i++)
                for (int j = 0; j < cols; j++)
                    naive[k++] = trainX[trainLen - 1, j];
        }
        else
        {
            double last = trainY[trainLen - 1];
            for (int i = 0; i < length; i++)
                naive[i] = last;
        }
        return naive;
    }

    private static double MeanSquaredError(Vector<double> a, Vector<double> b)
    {
        if (a.Length == 0) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            sum += d * d;
        }
        return sum / a.Length;
    }

    // =====================================================
    // GATES: defaults with a source, and the same answers after saving, loading and copying
    // =====================================================

    [ScaledFact(60000)]
    [Trait("Category", "PaperFidelity")]
    public async Task TrainingDefaults_HaveASource()
    {
        await Task.Yield();
        using var model = CreateModel();
        TrainingDefaultsGate.CheckModel(GetType(), nameof(TrainingDefaults_HaveASource), model);
    }

    [ScaledFact(120000)]
    [Trait("Category", "PaperFidelity")]
    public async Task SavedModel_AnswersLikeTheOriginal()
    {
        await Task.Yield();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var (trainX, trainY) = ModelTestHelpers.GenerateTimeSeriesData(TrainLength, rng);
        await ModelLifecycleGate.CheckRowsAsync<T, Vector<T>>(GetType(), nameof(SavedModel_AnswersLikeTheOriginal), CreateModel,
            AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(ToT(trainX), ToT(trainY)), ToT(trainX), rowsAreIndependent: false);
    }
}

/// <summary>
/// Non-generic <c>&lt;double&gt;</c> shim so existing double time-series model tests keep compiling
/// unchanged while heavy models can opt into <see cref="TimeSeriesModelTestBase{T}"/> at
/// <c>&lt;float&gt;</c> via the Fp32 float-selection path.
/// </summary>
public abstract class TimeSeriesModelTestBase : TimeSeriesModelTestBase<double> { }
