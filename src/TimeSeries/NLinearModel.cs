using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;

using AiDotNet.Models.Parameters;

namespace AiDotNet.TimeSeries;

/// <summary>
/// NLinear — normalization-linear forecaster (Zeng et al., AAAI 2023). Subtracts the last value of the input
/// window (a simple per-window normalization that absorbs level/distribution shift), applies one linear map,
/// then adds the last value back. With DLinear it forms the pair of strong, current linear baselines that
/// frequently rival transformers on long-horizon forecasting.
/// </summary>
/// <typeparam name="T">Numeric type (float/double).</typeparam>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Are Transformers Effective for Time Series Forecasting?", "https://arxiv.org/abs/2205.13504", Year = 2023, Authors = "Ailing Zeng, Muxi Chen, Lei Zhang, Qiang Xu")]
public partial class NLinearModel<T> : TimeSeriesModelBase<T>
{
    private readonly NLinearOptions<T> _options;
    private readonly Random _random;
    // Window length, and the steps the map forecasts at once: ForecastHorizon, or 1 after training on a matrix of
    // windows, which holds one target per window. Not readonly: a saved model restores them (see RegisterState).
    private int _l;
    private int _steps;

    // The linear map from the window to the next _steps values (Zeng et al. 2023, Sec. 4: a weight of R^(T x L), all
    // steps at once): the L weights of step 1, then those of step 2, and so on, and after them the biases of the steps
    // from 2 on; the bias of step 1 is _b. With one step that is the layout every earlier version saved.
    [TrainableParameter]
    private Vector<T> _w;
    [TrainableParameter]
    private T _b;
    private readonly IGradientBasedOptimizer<T, Matrix<T>, Vector<T>>? _optimizer;

    // StandardScaler statistics (LTSF-Linear reference pipeline: the series is z-score normalized before
    // training/inference, then predictions are denormalized). Fit on the training data; identity until then.
    // Stored in double (with exact-double state persistence across Serialize/Deserialize and Clone/DeepCopy)
    // so training and inference apply the exact same affine transform even when subnormal Half statistics
    // (e.g. std ≈ 2.58e-8 on [0, 0, 0, Half.Epsilon]) would underflow to zero if rounded to T.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _xMean;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _xStd;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _yMean;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double _yStd;

    // Which formula the fitted bias was learned under (persisted by SerializeCore). Checkpoints written before the
    // identifier existed were fitted under the legacy formula, which added the x-normalized last value to the
    // y-normalized prediction unchanged; their bias only reproduces their forecasts under that formula.
    internal const int LegacyPredictionFormula = 1;
    internal const int CurrentPredictionFormula = 2;
    private int _predictionFormula = CurrentPredictionFormula;

    /// <param name="options">Model configuration (window, horizon, epochs, batch size, learning rate).</param>
    /// <param name="optimizer">
    /// Optimizer used to update the linear map. When <c>null</c>, defaults to <see cref="AdamOptimizer{T,TInput,TOutput}"/>
    /// — the optimizer the LTSF-Linear reference (Zeng et al., AAAI 2023) trains NLinear with — seeded from
    /// <see cref="NLinearOptions{T}.LearningRate"/>. Adam's per-parameter adaptive step keeps training scale-invariant,
    /// so it converges on large-magnitude series where a fixed-step SGD update diverges. Pass a fully configured
    /// optimizer to override the paper default; nothing here is hardcoded beyond that swappable default.
    /// </param>
    public NLinearModel(NLinearOptions<T>? options = null,
        IGradientBasedOptimizer<T, Matrix<T>, Vector<T>>? optimizer = null)
        : base(options ??= new NLinearOptions<T>())
    {
        _options = options;
        Options = _options;
        _random = RandomHelper.CreateSeededRandom(SeedOr(42));
        _l = Math.Max(2, _options.LookbackWindow);
        _steps = Math.Max(1, _options.ForecastHorizon);
        _w = InitialMap(_l, _steps);
        _b = NumOps.Zero;
        _xMean = 0.0;
        _xStd = 1.0;
        _yMean = 0.0;
        _yStd = 1.0;
        _optimizer = optimizer;
    }

    /// <summary>Weights of 1/L for every step, and zero biases for the steps from 2 on.</summary>
    private Vector<T> InitialMap(int l, int steps)
    {
        var weights = Engine.Fill(l * steps, NumOps.FromDouble(1.0 / l));
        return steps == 1 ? weights : Vector<T>.Concatenate(weights, new Vector<T>(steps - 1));
    }

    // Starts the map over when it is not of this size.
    private void SizeMap(int l, int steps)
    {
        bool sized = _l == l && _steps == steps && _w.Length == l * steps + steps - 1;
        _l = l;
        _steps = steps;
        if (sized) return;
        _w = InitialMap(l, steps);
        _b = NumOps.Zero;
    }

    /// <summary>Saves the size of the map with the model and restores it before the parameters.</summary>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareObject<int[]>(
            "NLinearModel.Geometry",
            () => new[] { _l, _steps },
            restored =>
            {
                if (restored is { Length: 2 })
                {
                    _options.LookbackWindow = restored[0];
                    SizeMap(Math.Max(2, restored[0]), Math.Max(1, restored[1]));
                }
            });
        // Earlier versions learned one step whatever ForecastHorizon said, and did not save the size.
        state.ResetWhenAbsent("NLinearModel.Geometry", () => SizeMap(_l, 1));
    }

    // The x-normalized last-L window of every row of a RAW [batch, cols] tensor in double precision. Each entry is
    // normalized BEFORE the non-finite clamp to 0.0, and short rows are zero-padded on the right in normalized space.
    //
    // Normalizing before the clamp is what keeps training and inference imputing in the SAME space: a
    // non-finite entry maps to 0.0 in normalized terms (the mean in raw terms) both while training and at
    // inference. Clamping raw values first would map it to (0 - _xMean) / _xStd instead, a gap that grows
    // with _xMean.
    private Tensor<double> NormalizedWindow(Tensor<double> raw, double xMean, double xStd)
    {
        int batch = raw.Shape[0];
        int count = raw.Shape[1];
        int start = Math.Max(0, count - _l);
        int take = Math.Min(_l, count);
        var window = take > 0
            ? Engine.TensorSlice(raw, new[] { 0, start }, new[] { batch, take })
            : new Tensor<double>(new[] { batch, 0 });
        window = Engine.TensorDivideScalar(Engine.TensorSubtractScalar(window, xMean), xStd);
        window = AiDotNet.Helpers.NanToNumHelper.Apply(Engine, window, 0.0, 0.0, 0.0);
        if (take < _l)
        {
            window = Engine.TensorConcatenate(new[] { window, new Tensor<double>(new[] { batch, _l - take }) }, 1);
        }

        return window;
    }

    // NLinear in the model's normalized space: subtract-last on the normalized window, linear map, add last
    // back. Returns the window minus its last value ([batch, L]) and the y-normalized prediction ([batch, steps]).
    // The last value is added back scaled into the TARGET's units: (x_L - xMean) / xStd · xStd / yStd, so the raw
    // forecast is x_L + yStd·(linear(x - x_L) + b) + (yMean - xMean), NLinear's x_L + linear(x - x_L) with the raw
    // last-value slope exactly one. The gap between the two means is NOT added here: it is part of the intercept b
    // (the target level at the input mean), so the optimizer never has to cancel a large input level with small
    // bias updates (windows of 1e20 with targets of 1 normalize to all zeros and predict exactly 1). The legacy
    // formula, kept for checkpoints fitted under it, added the x-normalized last value unscaled.
    private (Tensor<double> Centered, Tensor<double> Prediction) ForecastNormalized(
        Tensor<double> windowNorm, Vector<double> weights, double bias)
    {
        int batch = windowNorm.Shape[0];
        var last = Engine.TensorSlice(windowNorm, new[] { 0, _l - 1 }, new[] { batch, 1 });
        var centered = Engine.TensorSubtract(windowNorm, Engine.TensorBroadcastTo(last, new[] { batch, _l }));
        var map = _steps == 1
            ? Tensor<double>.FromVector(weights, new[] { _l, 1 })
            : Engine.TensorTranspose(Tensor<double>.FromVector(weights.GetSubVector(0, _l * _steps), new[] { _steps, _l }));
        var pred = Engine.TensorMatMul(centered, map);
        var lastAsTarget = _predictionFormula == LegacyPredictionFormula
            ? last
            : Engine.TensorMultiplyScalar(last, _xStd / _yStd);
        if (_steps == 1) return (centered, Engine.TensorAddScalar(Engine.TensorAdd(pred, lastAsTarget), bias));

        // The last value goes back into every step, and each step has its own bias.
        var biases = Vector<double>.Concatenate(new Vector<double>(new[] { bias }), weights.GetSubVector(_l * _steps, _steps - 1));
        var shape = new[] { batch, _steps };
        var level = Engine.TensorAdd(pred, Engine.TensorBroadcastTo(lastAsTarget, shape));
        return (centered, Engine.TensorAdd(level, Engine.TensorBroadcastTo(Tensor<double>.FromVector(biases, new[] { 1, _steps }), shape)));
    }


    /// <inheritdoc />
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        bool series = x.Columns == 1 && y.Length >= 2;
        (x, y) = SeriesWindows(x, y, _l);
        int n = x.Rows;
        // Consecutive windows of one series hold the later targets; a matrix of windows has only the next value.
        SizeMap(_l, series ? DirectSteps(_options.ForecastHorizon, n) : 1);
        using var _ = Tensors.Helpers.TensorArena.Suspend();
        // Every new fit learns its bias under the current formula, whatever checkpoint was loaded before.
        _predictionFormula = CurrentPredictionFormula;

        // StandardScaler fit (LTSF-Linear reference pipeline): z-score the inputs and targets so the
        // regression is solved in a magnitude-free space. This is what lets training converge on any series
        // scale — the bias/weights only ever need to reach O(1) — and it makes the model exactly translation-
        // and scaling-equivariant in the target (shifting/scaling y shifts/scales the denormalized output by
        // the same amount, since the normalized problem is unchanged). Separate x/y scalers: for a genuine
        // forecast x and y are the same series so they coincide (plain NLinear), but keeping them independent
        // is what makes the equivariance exact when only the target is transformed.
        var rows = Tensor<T>.FromMatrix(x).Cast<double>();
        var targets = Tensor<T>.FromVector(y, new[] { n, 1 }).Cast<double>();
        var (xMean, xStd, yMean, yStd) = FitScalers(rows, targets);

        // x-normalized windows and y-normalized targets — the whole regression runs in double scaler space so
        // Half statistics, small moments, and Adam's 1e-8 epsilon never overflow or underflow to 0/0.
        var windows = NormalizedWindow(rows, xMean, xStd);
        var targetsNorm = Engine.TensorDivideScalar(Engine.TensorSubtractScalar(targets, yMean), yStd);
        targetsNorm = AiDotNet.Helpers.NanToNumHelper.Apply(Engine, targetsNorm, 0.0, 0.0, 0.0);
        (windows, targetsNorm) = DirectTargets(windows, targetsNorm, _steps);
        n = windows.Shape[0];

        if (_optimizer is not null)
        {
            _optimizer.Reset();
            var theta = Vector<T>.Concatenate(_w, new Vector<T>(new[] { _b }));
            for (int epoch = 0; epoch < _options.Epochs; epoch++)
            {
                TrainingCancellationToken.ThrowIfCancellationRequested();
                var order = Enumerable.Range(0, n).OrderBy(_ => _random.Next()).ToArray();
                for (int batchStart = 0; batchStart < n; batchStart += _options.BatchSize)
                {
                    int batchEnd = Math.Min(batchStart + _options.BatchSize, n);
                    var batch = new Tensor<int>(new[] { batchEnd - batchStart }, new Vector<int>(
                        new ArraySegment<int>(order, batchStart, batchEnd - batchStart)));
                    theta = TrainBatchCustomOptimizer(windows, targetsNorm, batch, theta, _optimizer);
                }
            }

            return;
        }

        // Default optimizer (Adam, per LTSF-Linear reference) runs in double precision so repeated Train() calls
        // start from clean state and Half models never divide 0 / (0 + (Half)1e-8) = NaN.
        var defaultOptimizer = AdamOptimizer<double, Matrix<double>, Vector<double>>.CreateForFunction(
            new AdamOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = _options.LearningRate
            });
        var thetaDouble = Vector<double>.Concatenate(
            _w.AsTensor().Cast<double>().ToVector(),
            new Vector<double>(new[] { NumOps.ToDouble(_b) }));

        for (int epoch = 0; epoch < _options.Epochs; epoch++)
        {
            TrainingCancellationToken.ThrowIfCancellationRequested();
            var order = Enumerable.Range(0, n).OrderBy(_ => _random.Next()).ToArray();

            for (int batchStart = 0; batchStart < n; batchStart += _options.BatchSize)
            {
                int batchEnd = Math.Min(batchStart + _options.BatchSize, n);
                var batch = new Tensor<int>(new[] { batchEnd - batchStart }, new Vector<int>(
                    new ArraySegment<int>(order, batchStart, batchEnd - batchStart)));
                thetaDouble = TrainBatchDefaultOptimizer(windows, targetsNorm, batch, thetaDouble, defaultOptimizer);
            }
        }

        StoreDoubleTheta(thetaDouble);
    }

    private Vector<T> TrainBatchCustomOptimizer(
        Tensor<double> windows,
        Tensor<double> targetsNorm,
        Tensor<int> batch,
        Vector<T> theta,
        IGradientBasedOptimizer<T, Matrix<T>, Vector<T>> optimizer)
    {
        var weights = theta.GetSubVector(0, _w.Length).AsTensor().Cast<double>().ToVector();
        double bias = NumOps.ToDouble(theta.AsSpan()[_w.Length]);
        var gradD = ComputeBatchGradient(windows, targetsNorm, batch, weights, bias);
        var updated = JoinedParameterStep<T>.Run(optimizer, theta, gradD.AsTensor().Cast<T>().AsVector());
        updated.GetSubVector(0, _w.Length).CopyTo(_w.AsWritableSpan());
        _b = updated.AsSpan()[_w.Length];
        return updated;
    }

    private Vector<double> TrainBatchDefaultOptimizer(
        Tensor<double> windows,
        Tensor<double> targetsNorm,
        Tensor<int> batch,
        Vector<double> thetaDouble,
        AdamOptimizer<double, Matrix<double>, Vector<double>> optimizer)
    {
        var gradDouble = ComputeBatchGradient(
            windows, targetsNorm, batch, thetaDouble.GetSubVector(0, _w.Length), thetaDouble.AsSpan()[_w.Length]);
        return JoinedParameterStep<double>.Run(optimizer, thetaDouble, gradDouble);
    }

    private void StoreDoubleTheta(Vector<double> thetaDouble)
    {
        thetaDouble.GetSubVector(0, _w.Length).AsTensor().Cast<T>().AsVector().CopyTo(_w.AsWritableSpan());
        _b = NumOps.FromDouble(thetaDouble.AsSpan()[_w.Length]);
    }

    // Mean gradient of the 0.5*err^2 objective over the rows at `batch`
    // (dL/dw_j = err*(window_j - last), dL/db = err), in the order of the map. Each step has weights of its own, so its
    // part is that of a one-step model, however many steps there are.
    private Vector<double> ComputeBatchGradient(
        Tensor<double> windows, Tensor<double> targetsNorm, Tensor<int> batch, Vector<double> weights, double bias)
    {
        int bs = batch.Length;
        var (centered, predNorm) = ForecastNormalized(Engine.TensorIndexSelect(windows, batch, 0), weights, bias);
        var err = Engine.TensorSubtract(predNorm, Engine.TensorIndexSelect(targetsNorm, batch, 0));

        double inv = bs > 0 ? 1.0 / bs : 0.0;
        var map = Engine.TensorMatMul(Engine.TensorTranspose(centered), err);
        var g = (_steps == 1 ? map : Engine.TensorTranspose(map)).ToVector();
        var biases = Enumerable.Range(0, _steps)
            .Select(k => Engine.TensorSum(_steps == 1 ? err : Engine.TensorSlice(err, new[] { 0, k }, new[] { bs, 1 })) * inv)
            .ToArray();
        return Vector<double>.Concatenate(
            Engine.Multiply(g, inv), new Vector<double>(biases.Skip(1).Concat(biases.Take(1)).ToArray()));
    }

    // Fit z-score scalers over the training inputs (all window values) and targets.
    private (double XMean, double XStd, double YMean, double YStd) FitScalers(Tensor<double> x, Tensor<double> y)
    {
        var (xMean, xStd) = FitScaler(x);
        var (yMean, yStd) = FitScaler(y);
        _xMean = xMean;
        _xStd = xStd;
        _yMean = yMean;
        _yStd = yStd;
        return (xMean, xStd, yMean, yStd);
    }

    // Mean and population std of the finite entries (identity scaler when there are none). Only genuinely
    // constant series (max == min) use unit scale; non-degenerate small-amplitude series (including subnormal
    // Half inputs whose std is ~2.58e-8) keep their exact double std rather than collapsing to 1.0.
    private (double Mean, double Std) FitScaler(Tensor<double> v)
    {
        var finite = Engine.TensorIsFinite(v);
        var zeros = Engine.TensorZerosLike(v);
        int count = Engine.TensorCountNonzero(Engine.TensorWhere(finite, Engine.TensorOnesLike(v), zeros));
        if (count == 0)
        {
            return (0.0, 1.0);
        }

        var posInf = Engine.TensorFullLike(v, double.PositiveInfinity);
        var negInf = Engine.TensorFullLike(v, double.NegativeInfinity);
        double min = Engine.TensorMinValue(Engine.TensorWhere(finite, v, posInf));
        double max = Engine.TensorMaxValue(Engine.TensorWhere(finite, v, negInf));
        if (!(max > min))
        {
            return (min, 1.0);
        }

        double mean = Engine.TensorSum(Engine.TensorWhere(finite, v, zeros)) / count;
        var deviations = Engine.TensorWhere(finite, Engine.TensorSubtractScalar(v, mean), zeros);
        double std = Math.Sqrt(Engine.TensorSum(Engine.TensorMultiply(deviations, deviations)) / count);
        if (!(std > 0.0) || double.IsNaN(std) || double.IsInfinity(std))
        {
            return (mean, 1.0);
        }

        return (mean, std);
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
    /// One window gives <see cref="NLinearOptions{T}.ForecastHorizon"/> steps at once; a longer forecast is a run of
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
        double predDouble = StepsAfter(input)[0, 0];
        if (double.IsNaN(predDouble) || double.IsInfinity(predDouble))
        {
            return NumOps.Zero;
        }

        T pred = NumOps.FromDouble(predDouble);
        return NumOps.IsNaN(pred) || NumOps.IsInfinity(pred) ? NumOps.Zero : pred;
    }

    // The values of all steps after a window, in the model's own terms. The caller guards them.
    private Vector<T> PredictSteps(Vector<T> input) => StepsAfter(input).Cast<T>().ToVector();

    // [1, steps] in the units of the target.
    private Tensor<double> StepsAfter(Vector<T> input)
    {
        if (!(_xStd > 0.0) || double.IsNaN(_xStd) || double.IsInfinity(_xStd)
            || !(_yStd > 0.0) || double.IsNaN(_yStd) || double.IsInfinity(_yStd))
        {
            throw new InvalidOperationException("NLinear scaler standard deviations must be finite and strictly positive.");
        }

        var raw = Tensor<T>.FromVector(input, new[] { 1, input.Length }).Cast<double>();
        var window = NormalizedWindow(raw, _xMean, _xStd);
        var weights = _w.AsTensor().Cast<double>().ToVector();
        double bias = NumOps.ToDouble(_b);
        return Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(ForecastNormalized(window, weights, bias).Prediction, _yStd), _yMean);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "NLinear",
            Description = "Normalization-linear forecaster (subtract-last + linear) — strong simple baseline (Zeng et al. 2023)",
            Complexity = ParameterCount,
            FeatureCount = _options.LookbackWindow,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "LookbackWindow", _options.LookbackWindow },
                { "ForecastHorizon", _options.ForecastHorizon },
            },
        };
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new NLinearModel<T>(new NLinearOptions<T>(_options));

    // Precedes the prediction-formula identifier written after the base payload ("NLIN").
    internal const int PredictionFormulaMarker = 0x4E4C494E;

    /// <summary>Writes the prediction-formula identifier the fitted bias belongs to.</summary>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(PredictionFormulaMarker);
        writer.Write(_predictionFormula);
    }

    /// <summary>
    /// Reads the prediction-formula identifier. A payload without one was fitted under the legacy formula and keeps
    /// predicting with it, so a loaded checkpoint forecasts exactly what it did when it was saved.
    /// </summary>
    /// <exception cref="InvalidDataException">The identifier names an unknown formula.</exception>
    protected override void DeserializeCore(BinaryReader reader)
    {
        int formula = LegacyPredictionFormula;
        if (reader.BaseStream.Length - reader.BaseStream.Position >= 2 * sizeof(int) && reader.ReadInt32() == PredictionFormulaMarker)
        {
            formula = reader.ReadInt32();
        }

        if (formula != LegacyPredictionFormula && formula != CurrentPredictionFormula)
        {
            throw new InvalidDataException(
                $"This {GetType().Name} was saved with unknown prediction formula {formula}; this version reads formulas " +
                $"{LegacyPredictionFormula} and {CurrentPredictionFormula}.");
        }

        _predictionFormula = formula;
    }
}
