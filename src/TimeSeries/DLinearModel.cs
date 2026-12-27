using AiDotNet.Optimizers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

using AiDotNet.Models.Parameters;

namespace AiDotNet.TimeSeries;

/// <summary>
/// DLinear — decomposition-linear forecaster (Zeng et al., AAAI 2023, "Are Transformers Effective for Time
/// Series Forecasting?"). The input window is split into a trend (moving average) and a seasonal remainder;
/// a separate linear map projects each to the forecast, and the two are summed. It is deliberately simple
/// yet a strong, current baseline that often matches or beats heavier transformers on long-horizon
/// benchmarks — the right "do we even need attention?" control in any SOTA panel.
/// </summary>
/// <typeparam name="T">Numeric type (float/double).</typeparam>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Are Transformers Effective for Time Series Forecasting?", "https://arxiv.org/abs/2205.13504", Year = 2023, Authors = "Ailing Zeng, Muxi Chen, Lei Zhang, Qiang Xu")]
public partial class DLinearModel<T> : TimeSeriesModelBase<T>
{
    private readonly DLinearOptions<T> _options;
    private readonly Random _random;
    // Window length and moving-average kernel. Not readonly: a saved model restores them (see RegisterState).
    private int _l;
    private int _kernel;

    // Two linear maps from the length-L window to a scalar next-step forecast (ForecastHorizon=1 in the
    // supervised harness): seasonal and trend weights + biases.
    [TrainableParameter]
    private Vector<T> _wSeasonal;
    [TrainableParameter]
    private Vector<T> _wTrend;
    [TrainableParameter]
    private T _bSeasonal;
    [TrainableParameter]
    private T _bTrend;

    // The StandardScaler of the LTSF-Linear reference pipeline (Zeng et al. 2023), fitted on the training data so
    // the maps are fitted on values of order one whatever the series' level and scale. Fitted on raw values, the
    // batch gradient window · error of a series around 50 over a 24-value window made every step overshoot at any
    // usable learning rate, and the forecast came back non-finite (reported as zero).
    //
    // The input rows and the targets get SEPARATE scalers (as NLinear does, and as the reference scales every
    // column on its own statistics). Issue #2851: one scaler fitted on the targets and applied to the rows is right
    // only when each row is a window of the target series itself. When the rows are feature columns and the target
    // has a small spread (returns, std ~1e-2), the rows were blown up ~100x, the fit diverged and every prediction
    // collapsed to one constant.
    //
    // Fitted state, so it is saved and restored with the maps: without it a reloaded model forecast with the
    // identity scaler, in the wrong units.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _xMean;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _xStd = 1.0;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _yMean;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _yStd = 1.0;

    public DLinearModel(DLinearOptions<T>? options = null)
        : base(options ??= new DLinearOptions<T>())
    {
        _options = options;
        Options = _options;
        _random = RandomHelper.CreateSeededRandom(SeedOr(42));

        _l = Math.Max(2, _options.LookbackWindow);
        _kernel = KernelFor(_options.MovingAverageKernel, _l);

        // Initialize both maps to a uniform 1/L (a moving-average-like start), the common DLinear init.
        T uniform = NumOps.FromDouble(1.0 / _l);
        _wSeasonal = Engine.Fill(_l, uniform);
        _wTrend = Engine.Fill(_l, uniform);
        _bSeasonal = NumOps.Zero;
        _bTrend = NumOps.Zero;
    }

    /// <summary>The odd moving-average kernel for <paramref name="requested"/> over a window of <paramref name="l"/>.</summary>
    private static int KernelFor(int requested, int l)
    {
        int k = Math.Max(1, Math.Min(requested, l));
        return k % 2 == 0 ? k + 1 : k; // odd kernel for a centered moving average
    }

    /// <summary>
    /// Saves the window geometry with the model and restores it BEFORE the parameters.
    /// </summary>
    /// <remarks>
    /// Issue #2851: a saved <c>AiModelResult</c> is reloaded into a skeleton built from the type's DEFAULT options,
    /// then the model's bytes are applied. The geometry came only from the constructor's options, so a model trained
    /// with <c>LookbackWindow = 16</c> came back with 24-value maps and a 25-value kernel, and forecast different
    /// values after every save and load. The geometry is structural state, so the maps are resized to it before the
    /// flat parameter vector is written into them.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareObject<int[]>(
            "DLinearModel.Geometry",
            // The geometry the maps were fitted with, not the options object the caller may still change.
            () => new[] { _l, _kernel },
            restored =>
            {
                if (restored is { Length: 2 })
                {
                    RestoreGeometry(restored[0], restored[1]);
                }
            });

        // Checkpoints written before the scaler was split into input and target scalers persisted ONE shared
        // scaler under the generated keys of its old fields. Keep reading those keys (never writing them) and
        // restore the shared statistics into both pairs, as the old model applied them; otherwise such a
        // checkpoint reloads with the identity scaler and forecasts in the wrong units.
        state.DeclareDouble("DLinearModel._scaleMean", () => _yMean, value => { _xMean = value; _yMean = value; });
        state.ReadOnlyFromLegacyPayloads("DLinearModel._scaleMean");
        state.DeclareDouble("DLinearModel._scaleStd", () => _yStd, value => { _xStd = value; _yStd = value; });
        state.ReadOnlyFromLegacyPayloads("DLinearModel._scaleStd");
    }

    private void RestoreGeometry(int lookbackWindow, int movingAverageKernel)
    {
        _options.LookbackWindow = lookbackWindow;
        _options.MovingAverageKernel = movingAverageKernel;
        int l = Math.Max(2, lookbackWindow);
        _kernel = KernelFor(movingAverageKernel, l);
        if (_l == l && _wSeasonal.Length == l && _wTrend.Length == l)
        {
            return;
        }

        _l = l;
        T uniform = NumOps.FromDouble(1.0 / l);
        _wSeasonal = Engine.Fill(l, uniform);
        _wTrend = Engine.Fill(l, uniform);
    }

    /// <summary>
    /// Centered moving-average trend (edge-padded by replication) and the seasonal remainder of every row of
    /// <paramref name="windows"/> ([batch, L]).
    /// </summary>
    /// <remarks>
    /// The model is fitted and evaluated in double, as master did, and the maps are stored in T. In Half the
    /// batch gradient window · error of series in the hundreds overflows past 65504.
    /// </remarks>
    private (Tensor<double> Trend, Tensor<double> Seasonal) Decompose(Tensor<double> windows)
    {
        int half = _kernel / 2;
        var padded = Engine.PadNd<double>(windows, new[] { half, half }, AiDotNet.Tensors.Engines.PadMode.Replicate);

        // [batch, L, kernel] sliding windows summed over the kernel axis, in master's offset order.
        var sums = Engine.ReduceSum(Engine.TensorUnfold(padded, 1, _kernel, 1), new[] { 2 }, keepDims: false);
        var trend = Engine.TensorDivideScalar(sums, (double)_kernel);
        return (trend, Engine.TensorSubtract(windows, trend));
    }

    private Tensor<double> Forecast(Tensor<double> trend, Tensor<double> seasonal, DoubleMaps maps)
    {
        var seasonalPart = Engine.TensorMatMul(seasonal, Tensor<double>.FromVector(maps.Seasonal, new[] { _l, 1 }));
        var trendPart = Engine.TensorMatMul(trend, Tensor<double>.FromVector(maps.Trend, new[] { _l, 1 }));
        return Engine.TensorAddScalar(Engine.TensorAdd(seasonalPart, trendPart), maps.SeasonalBias + maps.TrendBias);
    }

    /// <summary>
    /// The last <paramref name="l"/> columns of every row of <paramref name="rows"/> ([batch, cols]),
    /// zero-padded on the right when there are fewer columns, with non-finite values replaced by zero.
    /// </summary>
    private Tensor<double> LastWindow(Tensor<double> rows, int l)
    {
        int batch = rows.Shape[0];
        int cols = rows.Shape[1];
        int start = Math.Max(0, cols - l);
        int take = Math.Min(l, cols);
        var window = take > 0
            ? Engine.TensorSlice(rows, new[] { 0, start }, new[] { batch, take })
            : new Tensor<double>(new[] { batch, 0 });
        if (take < l)
        {
            window = Engine.TensorConcatenate(new[] { window, new Tensor<double>(new[] { batch, l - take }) }, 1);
        }

        return AiDotNet.Helpers.NanToNumHelper.Apply(Engine, window, 0.0, 0.0, 0.0);
    }

    /// <summary>The seasonal and trend maps in double, for fitting and forecasting.</summary>
    private sealed class DoubleMaps
    {
        public DoubleMaps(Vector<double> seasonal, Vector<double> trend, double seasonalBias, double trendBias)
        {
            Seasonal = seasonal;
            Trend = trend;
            SeasonalBias = seasonalBias;
            TrendBias = trendBias;
        }

        public Vector<double> Seasonal { get; }
        public Vector<double> Trend { get; }
        public double SeasonalBias { get; set; }
        public double TrendBias { get; set; }
    }

    private DoubleMaps MapsAsDouble() => new DoubleMaps(
        _wSeasonal.AsTensor().Cast<double>().ToVector(),
        _wTrend.AsTensor().Cast<double>().ToVector(),
        NumOps.ToDouble(_bSeasonal),
        NumOps.ToDouble(_bTrend));

    private void StoreMaps(DoubleMaps maps)
    {
        maps.Seasonal.AsTensor().Cast<T>().AsVector().CopyTo(_wSeasonal.AsWritableSpan());
        maps.Trend.AsTensor().Cast<T>().AsVector().CopyTo(_wTrend.AsWritableSpan());
        _bSeasonal = NumOps.FromDouble(maps.SeasonalBias);
        _bTrend = NumOps.FromDouble(maps.TrendBias);
    }

    /// <inheritdoc />
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        (x, y) = SeriesWindows(x, y, _l);
        int n = x.Rows;
        var rows = Tensor<T>.FromMatrix(x).Cast<double>();
        var targets = Tensor<T>.FromVector(y, new[] { n, 1 }).Cast<double>();
        // Fitted on the columns the window keeps: columns it discards must not move the scale of the ones it uses.
        (_xMean, _xStd) = FitScaler(RetainedColumns(rows, _l));
        (_yMean, _yStd) = FitScaler(targets);
        rows = Scale(rows, _xMean, _xStd);
        targets = Scale(targets, _yMean, _yStd);
        var maps = MapsAsDouble();
        // The authors train with Adam (LTSF-Linear, exp/exp_main.py: optim.Adam), which their learning rate is meant for. In plain
        // gradient steps of that size the maps hardly leave their starting values.
        var optimizer = AdamOptimizer<double, Matrix<double>, Vector<double>>.CreateForFunction(
            new AdamOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = _options.LearningRate });

        for (int epoch = 0; epoch < _options.Epochs; epoch++)
        {
            TrainingCancellationToken.ThrowIfCancellationRequested();
            var order = Enumerable.Range(0, n).OrderBy(_ => _random.Next()).ToArray();

            // Per-sample errors of the epoch, to report a mean squared error below.
            var epochErrors = new List<Tensor<double>>();

            for (int batchStart = 0; batchStart < n; batchStart += _options.BatchSize)
            {
                int batchEnd = Math.Min(batchStart + _options.BatchSize, n);
                var batch = new Tensor<int>(new[] { batchEnd - batchStart }, new Vector<int>(
                    new ArraySegment<int>(order, batchStart, batchEnd - batchStart)));
                epochErrors.Add(TrainBatch(rows, targets, batch, maps, optimizer));
            }

            StoreMaps(maps);

            // Report every epoch, including a fully diverged one (no finite sample): a non-finite loss counts
            // as non-improving, so the training callback and patience-based early stopping still fire for the
            // worst-case divergence this feature is meant to guard against.
            if (!ReportEpoch(epoch, _options.Epochs, EpochLoss(epochErrors)))
            {
                break;
            }
        }
    }

    /// <summary>
    /// The last <paramref name="l"/> columns of every row of <paramref name="rows"/>, without padding: the raw
    /// values <see cref="LastWindow"/> keeps.
    /// </summary>
    private Tensor<double> RetainedColumns(Tensor<double> rows, int l)
    {
        int cols = rows.Shape[1];
        int take = Math.Min(l, cols);
        return take == cols
            ? rows
            : Engine.TensorSlice(rows, new[] { 0, cols - take }, new[] { rows.Shape[0], take });
    }

    /// <summary>
    /// Mean and population standard deviation of the finite entries of <paramref name="values"/>; the identity
    /// scaler (0, 1) when there are none, and unit scale for a constant series.
    /// </summary>
    /// <remarks>
    /// Finite values near <see cref="double.MaxValue"/> overflow a plain sum to infinity, so in that case the
    /// statistics are recomputed in units of the largest magnitude: the mean stays finite and the deviation is
    /// capped at <see cref="double.MaxValue"/>.
    /// </remarks>
    private (double Mean, double Std) FitScaler(Tensor<double> values)
    {
        if (values.Length == 0)
        {
            return (0.0, 1.0);
        }

        var finite = Engine.TensorIsFinite(values);
        var zeros = Engine.TensorZerosLike(values);
        int count = Engine.TensorCountNonzero(Engine.TensorWhere(finite, Engine.TensorOnesLike(values), zeros));
        if (count == 0)
        {
            return (0.0, 1.0);
        }

        var finiteValues = Engine.TensorWhere(finite, values, zeros);
        var (mean, deviation) = Moments(finiteValues, finite, zeros, count);
        if (double.IsInfinity(mean) || double.IsNaN(mean) || double.IsInfinity(deviation) || double.IsNaN(deviation))
        {
            double peak = Engine.TensorMaxValue(Engine.TensorAbs(finiteValues));
            var (unitMean, unitDeviation) = Moments(Engine.TensorDivideScalar(finiteValues, peak), finite, zeros, count);
            mean = unitMean * peak;
            deviation = Math.Min(unitDeviation * peak, double.MaxValue);
        }

        return deviation > 0.0 && !double.IsInfinity(deviation) && !double.IsNaN(deviation)
            ? (mean, deviation)
            : (mean, 1.0);
    }

    private (double Mean, double Deviation) Moments(
        Tensor<double> finiteValues, Tensor<AiDotNet.Tensors.Bit> finite, Tensor<double> zeros, int count)
    {
        double mean = Engine.TensorSum(finiteValues) / count;
        var centered = Engine.TensorWhere(finite, Engine.TensorSubtractScalar(finiteValues, mean), zeros);
        return (mean, Math.Sqrt(Engine.TensorSum(Engine.TensorMultiply(centered, centered)) / count));
    }

    // Divided before subtracting, so values of opposite sign near double.MaxValue cannot overflow the difference.
    private Tensor<double> Scale(Tensor<double> values, double mean, double std) =>
        Engine.TensorSubtractScalar(Engine.TensorDivideScalar(values, std), mean / std);

    /// <summary>One mini-batch gradient step on the rows at <paramref name="batch"/>; returns the batch errors.</summary>
    private Tensor<double> TrainBatch(Tensor<double> rows, Tensor<double> targets, Tensor<int> batch, DoubleMaps maps,
        AdamOptimizer<double, Matrix<double>, Vector<double>> optimizer)
    {
        int bs = batch.Length;
        var window = LastWindow(Engine.TensorIndexSelect(rows, batch, 0), _l);
        var (trend, seasonal) = Decompose(window);
        var err = Engine.TensorSubtract(Forecast(trend, seasonal, maps), Engine.TensorIndexSelect(targets, batch, 0));

        // The gradient of the mean squared error over the batch. The two biases have the same one.
        double scale = 2.0 / bs;
        var gS = Engine.TensorMatMul(Engine.TensorTranspose(seasonal), err).ToVector();
        var gT = Engine.TensorMatMul(Engine.TensorTranspose(trend), err).ToVector();
        double gB = Engine.TensorSum(err);
        var gradient = Engine.Multiply(Vector<double>.Concatenate(gS, gT, new Vector<double>(new[] { gB, gB })), scale);
        var parameters = Vector<double>.Concatenate(maps.Seasonal, maps.Trend, new Vector<double>(new[] { maps.SeasonalBias, maps.TrendBias }));
        var updated = JoinedParameterStep<double>.Run(optimizer, parameters, gradient);
        updated.GetSubVector(0, _l).CopyTo(maps.Seasonal.AsWritableSpan());
        updated.GetSubVector(_l, _l).CopyTo(maps.Trend.AsWritableSpan());
        (maps.SeasonalBias, maps.TrendBias) = (updated.AsSpan()[2 * _l], updated.AsSpan()[2 * _l + 1]);
        return err;
    }

    /// <summary>Mean squared error over the finite errors of an epoch; +infinity when none is finite.</summary>
    private T EpochLoss(List<Tensor<double>> epochErrors)
    {
        double loss = double.PositiveInfinity;
        if (epochErrors.Count > 0)
        {
            var errors = Engine.TensorConcatenate(epochErrors.ToArray(), 0);
            var finite = Engine.TensorIsFinite(errors);
            var zeros = Engine.TensorZerosLike(errors);
            int samples = Engine.TensorCountNonzero(Engine.TensorWhere(finite, Engine.TensorOnesLike(errors), zeros));
            if (samples > 0)
            {
                var kept = Engine.TensorWhere(finite, errors, zeros);
                loss = Engine.TensorSum(Engine.TensorMultiply(kept, kept)) / samples;
            }
        }

        return NumOps.FromDouble(loss);
    }

    /// <inheritdoc />
    /// <remarks>
    /// A one-column input is a time index, not a window: as many rows as training observations are those
    /// observations (each predicted from the values before it), and any other number are the steps after them. A
    /// matrix of windows gets the value after each row.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input) =>
        TryForecastSeriesWindows(input, _l, PredictWindow, out var forecasts) ? forecasts : base.Predict(input);

    /// <inheritdoc />
    public override Vector<T> Forecast(Vector<T> history, int steps) => ForecastFromWindows(history, steps, _l, PredictWindow);

    /// <inheritdoc />
    /// <param name="input">A window of the most recent values, oldest first, taken to end where training ended (the network reads its last LookbackWindow values; a shorter window is padded). It is not lag features: use <c>Forecast(history, steps)</c> for several steps after a history.</param>
    /// <remarks>
    /// The input is a window of the most recent values, oldest first, taken to end where training ended: the
    /// value returned is the first step of <c>Forecast</c> of the same values. The fitted trend of the times the
    /// window covers is taken out before the network reads it (the network was trained on windows without it), and
    /// the trend of the next time is put back.
    /// </remarks>
    public override T PredictSingle(Vector<T> input) => NextAfterWindow(input, PredictWindow);

    // Predict(lookback, horizon) is Forecast of the lookback: the trend advances with each step.
    private protected override bool LookbackPredictIsForecast => true;

    // The value after a window in the model's own terms (the fitted trend taken out), in the same terms.
    private T PredictWindow(Vector<T> input)
    {
        // Scaled first and windowed second, exactly as in training: a short row is padded (and a non-finite value
        // replaced) with zero in SCALED space, which is the training mean. Windowing first padded with raw zero,
        // which scales to -mean/std, a value training never saw in that place.
        var raw = Tensor<T>.FromVector(input, new[] { 1, input.Length }).Cast<double>();
        var window = LastWindow(Scale(raw, _xMean, _xStd), _l);
        var (trend, seasonal) = Decompose(window);
        T pred = NumOps.FromDouble(Forecast(trend, seasonal, MapsAsDouble())[0, 0] * _yStd + _yMean);
        return NumOps.IsNaN(pred) || NumOps.IsInfinity(pred) ? NumOps.Zero : pred;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "DLinear",
            Description = "Decomposition-linear forecaster (trend + seasonal linear maps) — strong simple baseline (Zeng et al. 2023)",
            Complexity = ParameterCount,
            FeatureCount = _options.LookbackWindow,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "LookbackWindow", _options.LookbackWindow },
                { "ForecastHorizon", _options.ForecastHorizon },
                { "MovingAverageKernel", _kernel },
            },
        };
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new DLinearModel<T>(new DLinearOptions<T>(_options));
}
