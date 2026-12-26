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
    // The steps the maps forecast at once: ForecastHorizon, or 1 after training on a matrix of windows, which holds
    // one target per window.
    private int _steps;

    // Two linear maps from the length-L window to the next _steps values (Zeng et al. 2023, Sec. 4: one weight of
    // R^(T x L) per component, all steps at once). Each vector holds the L weights of step 1, then those of step 2, and
    // so on, and after them the biases of the steps from 2 on; the bias of step 1 has its own field. With one step that
    // is the layout every earlier version saved.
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
        _steps = Math.Max(1, _options.ForecastHorizon);

        // Initialize both maps to a uniform 1/L (a moving-average-like start), the common DLinear init.
        _wSeasonal = InitialMap(_l, _steps);
        _wTrend = InitialMap(_l, _steps);
        _bSeasonal = NumOps.Zero;
        _bTrend = NumOps.Zero;
    }

    /// <summary>Weights of 1/L for every step, and zero biases for the steps from 2 on.</summary>
    private Vector<T> InitialMap(int l, int steps)
    {
        var weights = Engine.Fill(l * steps, NumOps.FromDouble(1.0 / l));
        return steps == 1 ? weights : Vector<T>.Concatenate(weights, new Vector<T>(steps - 1));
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
            // The geometry the maps were fitted with, not the options object the caller may still change. Two numbers
            // mean one step: what earlier versions wrote whatever ForecastHorizon said, since they learned one step.
            () => _steps == 1 ? new[] { _l, _kernel } : new[] { _l, _kernel, _steps },
            restored =>
            {
                if (restored is { Length: 2 or 3 })
                {
                    RestoreGeometry(restored[0], restored[1], restored.Length == 3 ? restored[2] : 1);
                }
            });
        state.ResetWhenAbsent("DLinearModel.Geometry", () => RestoreGeometry(_l, _kernel, 1));

        // Checkpoints written before the scaler was split into input and target scalers persisted ONE shared
        // scaler under the generated keys of its old fields. Keep reading those keys (never writing them) and
        // restore the shared statistics into both pairs, as the old model applied them; otherwise such a
        // checkpoint reloads with the identity scaler and forecasts in the wrong units.
        state.DeclareDouble("DLinearModel._scaleMean", () => _yMean, value => { _xMean = value; _yMean = value; });
        state.ReadOnlyFromLegacyPayloads("DLinearModel._scaleMean");
        state.DeclareDouble("DLinearModel._scaleStd", () => _yStd, value => { _xStd = value; _yStd = value; });
        state.ReadOnlyFromLegacyPayloads("DLinearModel._scaleStd");
    }

    private void RestoreGeometry(int lookbackWindow, int movingAverageKernel, int steps)
    {
        _options.LookbackWindow = lookbackWindow;
        _options.MovingAverageKernel = movingAverageKernel;
        int l = Math.Max(2, lookbackWindow);
        _kernel = KernelFor(movingAverageKernel, l);
        SizeMaps(l, Math.Max(1, steps));
    }

    // Starts both maps over when they are not of this size.
    private void SizeMaps(int l, int steps)
    {
        int size = l * steps + steps - 1;
        bool sized = _l == l && _steps == steps && _wSeasonal.Length == size && _wTrend.Length == size;
        _l = l;
        _steps = steps;
        if (sized) return;
        _wSeasonal = InitialMap(l, steps);
        _wTrend = InitialMap(l, steps);
        _bSeasonal = NumOps.Zero;
        _bTrend = NumOps.Zero;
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
        var sum = Engine.TensorAdd(
            Engine.TensorMatMul(seasonal, StepWeights(maps.Seasonal)), Engine.TensorMatMul(trend, StepWeights(maps.Trend)));
        if (_steps == 1) return Engine.TensorAddScalar(sum, maps.SeasonalBias + maps.TrendBias);
        var biases = Vector<double>.Concatenate(
            new Vector<double>(new[] { maps.SeasonalBias + maps.TrendBias }),
            (Vector<double>)Engine.Add(LaterBiases(maps.Seasonal), LaterBiases(maps.Trend)));
        return Engine.TensorAdd(
            sum, Engine.TensorBroadcastTo(Tensor<double>.FromVector(biases, new[] { 1, _steps }), new[] { sum.Shape[0], _steps }));
    }

    // The weights of a map as [L, steps].
    private Tensor<double> StepWeights(Vector<double> map) => _steps == 1
        ? Tensor<double>.FromVector(map, new[] { _l, 1 })
        : Engine.TensorTranspose(Tensor<double>.FromVector(map.GetSubVector(0, _l * _steps), new[] { _steps, _l }));

    private Vector<double> LaterBiases(Vector<double> map) => map.GetSubVector(_l * _steps, _steps - 1);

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
        bool series = x.Columns == 1 && y.Length >= 2;
        (x, y) = SeriesWindows(x, y, _l);
        int n = x.Rows;
        // Consecutive windows of one series hold the later targets; a matrix of windows has only the next value.
        SizeMaps(_l, series ? DirectSteps(_options.ForecastHorizon, n) : 1);
        var rows = Tensor<T>.FromMatrix(x).Cast<double>();
        var targets = Tensor<T>.FromVector(y, new[] { n, 1 }).Cast<double>();
        // Fitted on the columns the window keeps: columns it discards must not move the scale of the ones it uses.
        (_xMean, _xStd) = FitScaler(RetainedColumns(rows, _l));
        (_yMean, _yStd) = FitScaler(targets);
        rows = Scale(rows, _xMean, _xStd);
        targets = Scale(targets, _yMean, _yStd);
        (rows, targets) = DirectTargets(rows, targets, _steps);
        n = rows.Shape[0];
        var maps = MapsAsDouble();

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
                epochErrors.Add(TrainBatch(rows, targets, batch, maps));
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
    private Tensor<double> TrainBatch(Tensor<double> rows, Tensor<double> targets, Tensor<int> batch, DoubleMaps maps)
    {
        int bs = batch.Length;
        var window = LastWindow(Engine.TensorIndexSelect(rows, batch, 0), _l);
        var (trend, seasonal) = Decompose(window);
        var err = Engine.TensorSubtract(Forecast(trend, seasonal, maps), Engine.TensorIndexSelect(targets, batch, 0));

        // dMSE/dpred is proportional to the error (linear gradients), averaged over the batch. Each step has weights of
        // its own, so its map learns as the map of a one-step model does, however many steps there are.
        double step = bs > 0 ? _options.LearningRate / bs : 0.0;
        var biasGradients = Enumerable.Range(0, _steps)
            .Select(k => Engine.TensorSum(_steps == 1 ? err : Engine.TensorSlice(err, new[] { 0, k }, new[] { bs, 1 })))
            .ToArray();
        maps.Seasonal.SubtractInPlace(Engine.Multiply(MapGradient(seasonal, err, biasGradients), step));
        maps.Trend.SubtractInPlace(Engine.Multiply(MapGradient(trend, err, biasGradients), step));

        double biasStep = biasGradients[0] * step;
        maps.SeasonalBias -= biasStep;
        maps.TrendBias -= biasStep;
        return err;
    }

    // The gradient of one map in the order its vector holds the map.
    private Vector<double> MapGradient(Tensor<double> component, Tensor<double> err, double[] biasGradients)
    {
        var weights = Engine.TensorMatMul(Engine.TensorTranspose(component), err);
        return _steps == 1
            ? weights.ToVector()
            : Vector<double>.Concatenate(Engine.TensorTranspose(weights).ToVector(), new Vector<double>(biasGradients.Skip(1).ToArray()));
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
        TryForecastSeriesWindows(input, _l, PredictWindow, out var forecasts, _steps == 1 ? null : PredictSteps) ? forecasts : base.Predict(input);

    /// <inheritdoc />
    /// <remarks>
    /// One window gives <see cref="DLinearOptions{T}.ForecastHorizon"/> steps at once; a longer forecast is a run of
    /// such blocks, each continuing from the history and the blocks before it.
    /// </remarks>
    public override Vector<T> Forecast(Vector<T> history, int steps) => _steps == 1
        ? ForecastFromWindows(history, steps, _l, PredictWindow)
        : ForecastBlocksFromWindows(history, steps, _l, PredictSteps);

    /// <inheritdoc />
    /// <param name="input">A window of the most recent values, oldest first, taken to end where training ended (the network reads its last LookbackWindow values; a shorter window is padded). It is not lag features: use <c>Forecast(history, steps)</c> for several steps after a history.</param>
    /// <remarks>
    /// The input is a window of the most recent values, oldest first, taken to end where training ended: the
    /// value returned is the first step of <c>Forecast</c> of the same values. The fitted trend of the times the
    /// window covers is taken out before the network reads it (the network was trained on windows without it), and
    /// the trend of the next time is put back.
    /// </remarks>
    public override T PredictSingle(Vector<T> input) => NextAfterWindow(input, PredictWindow);

    // Earlier versions know one step only and would load the maps of several at their starting values.
    private protected override int SavedFormatVersion => _steps == 1 ? base.SavedFormatVersion : 3;

    // Predict(lookback, horizon) is Forecast of the lookback: the trend advances with each step.
    private protected override bool LookbackPredictIsForecast => true;

    // The value after a window in the model's own terms (the fitted trend taken out), in the same terms.
    private T PredictWindow(Vector<T> input)
    {
        T pred = NumOps.FromDouble(StepsAfter(input)[0, 0]);
        return NumOps.IsNaN(pred) || NumOps.IsInfinity(pred) ? NumOps.Zero : pred;
    }

    // The values of all steps after a window, in the model's own terms. The caller guards them.
    private Vector<T> PredictSteps(Vector<T> input) => StepsAfter(input).Cast<T>().ToVector();

    // [1, steps] in the units of the target.
    private Tensor<double> StepsAfter(Vector<T> input)
    {
        // Scaled first and windowed second, exactly as in training: a short row is padded (and a non-finite value
        // replaced) with zero in SCALED space, which is the training mean. Windowing first padded with raw zero,
        // which scales to -mean/std, a value training never saw in that place.
        var raw = Tensor<T>.FromVector(input, new[] { 1, input.Length }).Cast<double>();
        var window = LastWindow(Scale(raw, _xMean, _xStd), _l);
        var (trend, seasonal) = Decompose(window);
        return Engine.TensorAddScalar(Engine.TensorMultiplyScalar(Forecast(trend, seasonal, MapsAsDouble()), _yStd), _yMean);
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
