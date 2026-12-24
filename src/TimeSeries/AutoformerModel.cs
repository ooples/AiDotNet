using System.Collections.Concurrent;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements the Autoformer model for long-term time series forecasting with decomposition.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>The Long-Term Forecasting Challenge:</b>
/// Long-term time series forecasting requires models that can capture both fine-grained seasonal
/// patterns and long-term trends. Traditional approaches struggle because:
/// - RNNs have difficulty with long-range dependencies
/// - Transformers treat time series like text, ignoring continuous nature
/// - Neither explicitly models trend and seasonality separately
/// </para>
/// <para>
/// <b>The Autoformer Solution (Wu et al., NeurIPS 2021):</b>
/// Autoformer introduces three key innovations:
///
/// 1. <b>Series Decomposition Block:</b>
///    Progressive separation of trend and seasonal components at each layer.
///    Uses moving average to extract trend, remainder is seasonal.
///    Formula: Trend = MovingAvg(X), Seasonal = X - Trend
///
/// 2. <b>Auto-Correlation Mechanism:</b>
///    Replaces point-wise self-attention with period-based dependencies.
///    Finds correlations between sub-series and aggregates similar sub-sequences
///    based on their correlation strength.
///
/// 3. <b>Progressive Decomposition Architecture:</b>
///    Each encoder/decoder layer further refines the decomposition.
///    Seasonal and trend branches are processed separately and accumulated.
/// </para>
/// <para>
/// <b>For Beginners:</b> Autoformer is like having two experts work together:
/// - One expert focuses on the long-term direction (trend)
/// - One expert focuses on repeating patterns (seasonality)
///
/// Instead of looking at individual data points, it looks at how patterns repeat over time.
/// If today's pattern looks like last week's pattern, that's useful information!
///
/// Example use cases:
/// - Electricity demand forecasting (daily/weekly patterns)
/// - Retail sales prediction (seasonal buying patterns)
/// - Traffic flow prediction (rush hour patterns)
/// </para>
/// <para>
/// This class forecasts a univariate series (the reference's <c>features='S'</c>) with the network the official code
/// builds (<see cref="AutoformerNetwork{T}"/>, shared with the Finance Autoformer and checked against thuml/Autoformer),
/// and trains it as the reference's experiment does: the series standardized with training statistics, every window a
/// sample, Adam on the MSE over shuffled batches (the last incomplete batch dropped), the learning rate halved after every
/// epoch. The temporal embedding needs timestamps, which the time-series interface does not carry, so it is not used.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var inputMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var trainingLabels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var trainingMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create an Autoformer with auto-correlation for long-range forecasting
/// var options = new AutoformerOptions&lt;double&gt; { LookbackWindow = 96, ForecastHorizon = 24 };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AutoformerModel&lt;double&gt;(options))
///     .Build(trainingMatrix, trainingLabels);
/// Vector&lt;double&gt; forecast = result.Predict(inputMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting", "https://arxiv.org/abs/2106.13008", Year = 2021, Authors = "Haixu Wu, Jiehui Xu, Jianmin Wang, Mingsheng Long")]
public partial class AutoformerModel<T> : TimeSeriesModelBase<T>, ISupportsLossFunction<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Autoformer is a point forecaster trained with mean squared error (the reference's <c>loss='mse'</c>); any
    /// pointwise loss is meaningful.
    /// </remarks>
    public void SetLossFunction(ILossFunction<T> lossFunction) => ApplyLossFunction(lossFunction);

    private readonly AutoformerOptions<T> _options;
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();
    private readonly List<LayerBase<T>> _layers = new();
    private readonly AutoformerNetwork<T> _network;
    private readonly Random _random;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    // The reference's StandardScaler, fitted on the training series (mean and population standard deviation).
    private double _scaleMean;
    private double _scaleStd = 1.0;

    /// <summary>
    /// Initializes a new instance of the Autoformer model with the specified options.
    /// </summary>
    public AutoformerModel(AutoformerOptions<T>? options = null)
        : base(options ?? new AutoformerOptions<T>())
    {
        _options = (AutoformerOptions<T>)Options;
        var o = _options;
        if (o.LookbackWindow <= 0 || o.ForecastHorizon <= 0)
            throw new ArgumentException("LookbackWindow and ForecastHorizon must be positive.", nameof(options));
        if (o.LabelLength < 0 || o.LabelLength > o.LookbackWindow)
            throw new ArgumentException("LabelLength must be between 0 and LookbackWindow.", nameof(options));
        if (o.EmbeddingDim <= 0 || o.FeedForwardDim <= 0 || o.NumEncoderLayers <= 0 || o.NumDecoderLayers <= 0
            || o.NumAttentionHeads <= 0 || o.AutoCorrelationFactor <= 0)
            throw new ArgumentException("The Autoformer sizes must be positive.", nameof(options));
        if (o.MovingAverageKernel <= 0 || o.MovingAverageKernel % 2 == 0)
            throw new ArgumentException("MovingAverageKernel must be a positive odd number.", nameof(options));
        if (o.Epochs <= 0 || o.BatchSize <= 0 || o.LearningRate <= 0)
            throw new ArgumentException("Epochs, BatchSize and LearningRate must be positive.", nameof(options));

        int seed = RunSeed;
        _random = RandomHelper.CreateSeededRandom(seed + 1);
        // Univariate forecasting (the reference's features='S'): one input channel, one output.
        _network = new AutoformerNetwork<T>(Engine, _layers, new AutoformerConfiguration(
            EncoderInputs: 1, DecoderInputs: 1, Outputs: 1, o.EmbeddingDim, o.NumAttentionHeads, o.NumEncoderLayers,
            o.NumDecoderLayers, o.FeedForwardDim, o.MovingAverageKernel, o.AutoCorrelationFactor, o.DropoutRate, o.UseGelu,
            TimeFeatures: 0, o.LabelLength, o.ForecastHorizon));
        _network.InitializeLikeReference(RandomHelper.CreateSeededRandom(seed));
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        for (int i = 0; i < _layers.Count; i++)
            RegisterParameterComponent($"autoformer.layer{i}", _layers[i]);
    }

    private T Unscale(double value) => _numOps.FromDouble(value * _scaleStd + _scaleMean);

    // (x - mean) / std of every element.
    private Tensor<T> ScaleAll(Tensor<T> values)
        => Engine.TensorDivideScalar(Engine.TensorSubtractScalar(values, _numOps.FromDouble(_scaleMean)),
            _numOps.FromDouble(_scaleStd));

    // x * std + mean of every element.
    private Tensor<T> UnscaleAll(Tensor<T> values)
        => Engine.TensorAddScalar(Engine.TensorMultiplyScalar(values, _numOps.FromDouble(_scaleStd)),
            _numOps.FromDouble(_scaleMean));

    /// <summary>
    /// Trains the Autoformer as the reference's experiment does: the series is standardized with statistics of the
    /// training data, every window of LookbackWindow inputs and ForecastHorizon targets is a sample, and Adam minimizes the MSE of the forecast over shuffled batches (the last, incomplete batch dropped),
    /// its learning rate halved after every epoch.
    /// </summary>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        var o = _options;
        int lookback = o.LookbackWindow, horizon = o.ForecastHorizon;
        int samples = y.Length - lookback - horizon + 1;
        if (samples <= 0)
            throw new ArgumentException(
                $"Not enough data to build a single training sample. Require at least {lookback + horizon} points, got {y.Length}.", nameof(y));
        _trainingSeries = y.Clone();
        ModelParameters = new Vector<T>(1);
        ModelParameters[0] = _numOps.FromDouble(y.Length);

        // Population mean and standard deviation of the training series, accumulated in double as master did.
        // The network is trained on the series less its fitted trend (TimeSeriesRegressionOptions.Trend;
        // None leaves the series as it is): a window shows it a level and a short stretch of movement, and a
        // forecast rolled out from its own output drifted away from a series that keeps rising.
        Vector<T> detrended = ArimaEstimation.ToVector<T>(RemoveFittedTrend(ArimaEstimation.ToDoubles(y)));
        var series = Tensor<T>.FromVector(detrended);
        (_scaleMean, _scaleStd) = TimeSeriesEngineOps<T>.PopulationMeanStd(detrended);
        if (_scaleStd < 1e-12) _scaleStd = 1.0;
        // Every window of the scaled series: [samples, the history and then the target values of each sample].
        var windows = Engine.TensorUnfold(ScaleAll(series), 0, lookback + horizon, 1);

        var optimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = o.LearningRate,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
            LearningRateScheduler = new StepLRScheduler(o.LearningRate, stepSize: 1, gamma: 0.5),
            SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
        });
        var loss = TrainingLoss;
        var parameters = Training.TapeTrainingStep<T>.CollectParameters(_layers);
        int batchSize = Math.Min(o.BatchSize, samples);
        bool timeBounded = o.MaxTrainingTimeSeconds > 0;
        int epochs = timeBounded ? int.MaxValue : o.Epochs;

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            if (timeBounded && TrainingCancellationToken.IsCancellationRequested) break;
            TrainingCancellationToken.ThrowIfCancellationRequested();
            var order = Enumerable.Range(0, samples).OrderBy(_ => _random.Next()).ToArray();
            double lossSum = 0;
            int batches = 0;
            for (int start = 0; start + batchSize <= samples; start += batchSize)
            {
                if (timeBounded && TrainingCancellationToken.IsCancellationRequested) break;
                TrainingCancellationToken.ThrowIfCancellationRequested();
                var (history, target) = Batch(windows, order, start, batchSize);
                // Forward, loss, backward and the Adam update: one fused compiled plan when it applies (CPU or GPU),
                // the eager tape otherwise.
                T lossValue = TrainTapeBatch(Array.Empty<ITrainableLayer<T>>(), history, target,
                    step => _network.Forward(step, null, null, training: true, _random), loss.ComputeTapeLoss, optimizer,
                    extraParameters: parameters);
                lossSum += _numOps.ToDouble(lossValue);
                batches++;
            }
            optimizer.OnEpochEnd();
            if (batches > 0 && !ReportEpoch(epoch, timeBounded ? 0 : o.Epochs, _numOps.FromDouble(lossSum / batches)))
                break;
        }
    }

    // The windows of the given samples: history [B, LookbackWindow, 1] and the forecast target [B, ForecastHorizon, 1].
    private (Tensor<T> history, Tensor<T> target) Batch(Tensor<T> windows, int[] order, int start, int count)
    {
        int lookback = _options.LookbackWindow, horizon = _options.ForecastHorizon;
        var rows = new Tensor<int>(new[] { count }, new Vector<int>(new ArraySegment<int>(order, start, count)));
        var picked = Engine.TensorIndexSelect(windows, rows, 0);
        var history = Engine.TensorSlice(picked, new[] { 0, 0 }, new[] { count, lookback });
        var target = Engine.TensorSlice(picked, new[] { 0, lookback }, new[] { count, horizon });
        return (Engine.Reshape(history, new[] { count, lookback, 1 }), Engine.Reshape(target, new[] { count, horizon, 1 }));
    }

    // The unscaled forecast [1, ForecastHorizon] of the steps after a history of raw values, the last LookbackWindow
    // of them; a shorter history is extended to the left by repeating its first value.
    private Tensor<T> ForecastFrom(Vector<T> history) => ForecastFrom(history, Math.Max(_trainingSeries.Length, history.Length));

    // The same for a history whose last value is at time `end - 1`, counted from the start of training.
    private Tensor<T> ForecastFrom(Vector<T> history, int end)
        => ForecastFrom(history, new[] { 0 }, new[] { history.Length }, new[] { end });

    // The unscaled forecasts [count, ForecastHorizon] of several histories in one forward pass (each window is
    // forecast independently).
    // History b is values[firsts[b] .. ends[b]); its window is the last LookbackWindow of them, extended to the left
    // by repeating values[firsts[b]].
    // times[b] is the time of the first forecast step of history b, counted from the start of training: the fitted
    // trend of the history's times comes out before the network sees it, and that of the forecast
    // times go back onto the forecast.
    private Tensor<T> ForecastFrom(Vector<T> values, int[] firsts, int[] ends, int[] times)
    {
        int lookback = _options.LookbackWindow, count = ends.Length, horizon = _options.ForecastHorizon;
        var positions = new int[count * lookback];
        var removed = new double[count * lookback];
        var restored = new double[count * horizon];
        for (int b = 0; b < count; b++)
        {
            if (ends[b] <= firsts[b]) throw new ArgumentException("Autoformer needs at least one observed value to forecast from.");
            for (int t = 0; t < lookback; t++)
            {
                int index = Math.Max(firsts[b], ends[b] - lookback + t);
                positions[b * lookback + t] = index;
                removed[b * lookback + t] = TrendOffsetAt(times[b] - (ends[b] - index));
            }

            for (int h = 0; h < horizon; h++) restored[b * horizon + h] = TrendOffsetAt(times[b] + h);
        }
        var gathered = Engine.TensorIndexSelect(Tensor<T>.FromVector(values),
            new Tensor<int>(new[] { positions.Length }, new Vector<int>(positions)), 0);
        var window = Engine.Reshape(
            ScaleAll(Engine.TensorSubtract(gathered, Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(removed)))), new[] { count, lookback, 1 });
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        // Inference takes each series' own lags and draws nothing at random (dropout is off).
        var forecast = _network.Forward(window, null, null, training: false, _random);
        return Engine.TensorAdd(
            UnscaleAll(Engine.Reshape(forecast, new[] { count, horizon })),
            Engine.Reshape(Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(restored)), new[] { count, horizon }));
    }

    // The first forecast step of every row of [count, ForecastHorizon] forecasts, as [count, 1].
    private Tensor<T> FirstSteps(Tensor<T> forecasts)
        => Engine.TensorSlice(forecasts, new[] { 0, 0 }, new[] { forecasts.Shape[0], 1 });

    /// <summary>
    /// Predicts the series: with as many rows as the training series, the one-step forecast of each observation from
    /// the values before it; with one column (time steps), the forecasts of the next input.Rows steps after the
    /// training series, continued past ForecastHorizon by appending the forecasts to the history; otherwise each row is
    /// a history window and its prediction is <see cref="PredictSingle"/> of that row, all rows in one batched forward.
    /// </summary>
    /// <remarks>The first observation has no history to forecast from; its in-sample prediction is the training mean.
    /// Later observations with fewer than LookbackWindow predecessors use them, extended to the left by repeating the
    /// first.</remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (_trainingSeries.Length == 0) throw new InvalidOperationException("The model must be trained before predicting.");
        int n = input.Rows;
        if (n == 0) return new Vector<T>(0);
        int trained = _trainingSeries.Length;

        // Nothing precedes the first observation: it gets the mean of the training series.
        T first = GuardPrediction(_numOps.FromDouble(ArimaEstimation.ToDoubles(_trainingSeries).Average()));
        if (input.Columns != 1 && n == trained)
        {
            // As many rows as training observations, of several columns: the training observations, each
            // predicted from the window of observations before it exactly as PredictSingle predicts that
            // window on its own (a window given without a time is taken to end where training ended).
            if (n == 1) return new Vector<T>(new[] { first });
            int[] rowEnds = Enumerable.Range(1, n - 1).ToArray();
            var inSample = ForecastFrom(_trainingSeries, new int[n - 1], rowEnds, Enumerable.Repeat(trained, n - 1).ToArray());
            return Vector<T>.Concatenate(new Vector<T>(new[] { first }), GuardPredictions(FirstSteps(inSample)));
        }

        if (input.Columns != 1)
        {
            // Several columns: each row is a history window ending where training ended, and gets the first step
            // after it.
            int columns = input.Columns;
            var firsts = Enumerable.Range(0, n).Select(i => i * columns).ToArray();
            var ends = Enumerable.Range(1, n).Select(i => i * columns).ToArray();
            var times = Enumerable.Repeat(Math.Max(trained, columns), n).ToArray();
            return FirstSteps(ForecastFrom(input.ToRowVector(), firsts, ends, times)).ToVector();
        }

        // One column: each row asks about a time (ForecastPositions). A time inside training gets the first
        // forecast step from the observations before it, and a time past the end the model's forecast,
        // continued from its own forecasts.
        int[] positions = ForecastPositions(input, trained);
        int beyond = Math.Max(positions.Max() - trained + 1, 0);
        T[] ahead = beyond > 0 ? Continue(_trainingSeries, beyond).ToArray() : Array.Empty<T>();
        int[] inside = positions.Where(position => position > 0 && position < trained).Distinct().ToArray();
        var oneStep = new Dictionary<int, T>();
        if (inside.Length > 0)
        {
            T[] steps = GuardPredictions(FirstSteps(ForecastFrom(_trainingSeries, new int[inside.Length], inside, inside))).ToArray();
            for (int i = 0; i < inside.Length; i++) oneStep[inside[i]] = steps[i];
        }

        var values = new T[n];
        for (int i = 0; i < n; i++)
        {
            int position = positions[i];
            values[i] = position >= trained ? ahead[position - trained] : position == 0 ? first : oneStep[position];
        }

        return new Vector<T>(values);
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to
    /// end where the training series ended (or to run past it, when it is longer): the model's forecast of its
    /// horizon, continued from its own forecasts for as long as asked.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (history is null) throw new ArgumentNullException(nameof(history), "History cannot be null.");
        if (_trainingSeries.Length == 0) throw new InvalidOperationException("The model must be trained before forecasting.");
        if (steps <= 0) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        if (history.Length == 0) throw new ArgumentException("The history must hold at least one value.", nameof(history));

        // (The base forecast handed PredictSingle lag features, newest first with a step counter, and
        // PredictSingle read them as a history.)
        return Continue(history, steps);
    }

    // The `steps` values after a history that starts where training started.
    private Vector<T> Continue(Vector<T> history, int steps)
    {
        var extended = history;
        while (extended.Length - history.Length < steps)
        {
            var forecast = GuardPredictions(ForecastFrom(extended, EndOf(history.Length) + extended.Length - history.Length));
            int taken = Math.Min(forecast.Length, steps - (extended.Length - history.Length));
            extended = Vector<T>.Concatenate(extended, forecast.GetSubVector(0, taken));
        }

        return extended.GetSubVector(history.Length, steps);
    }

    /// <summary>
    /// Predicts the value after the given history (its last LookbackWindow values).
    /// </summary>
    public override T PredictSingle(Vector<T> input) => FirstSteps(ForecastFrom(input)).ToVector()[0];

    /// <summary>
    /// Forecasts the ForecastHorizon values after the given history in one forward pass.
    /// </summary>
    public Vector<T> PredictMultiple(Vector<T> input)
    {
        return ForecastFrom(input).ToVector();
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var o = _options;
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["EmbeddingDim"] = o.EmbeddingDim,
                ["FeedForwardDim"] = o.FeedForwardDim,
                ["NumEncoderLayers"] = o.NumEncoderLayers,
                ["NumDecoderLayers"] = o.NumDecoderLayers,
                ["NumAttentionHeads"] = o.NumAttentionHeads,
                ["LookbackWindow"] = o.LookbackWindow,
                ["LabelLength"] = o.LabelLength,
                ["ForecastHorizon"] = o.ForecastHorizon,
                ["MovingAverageKernel"] = o.MovingAverageKernel,
                ["AutoCorrelationFactor"] = o.AutoCorrelationFactor,
            }
        };
    }

    /// <inheritdoc/>
    private protected override bool BuildsNetworkFromOptions => true;

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new AutoformerModel<T>(new AutoformerOptions<T>(_options));

    /// <inheritdoc />
    /// <remarks>The network's parameters are saved by the base through the registered layers; this adds the
    /// training series and the scaler.</remarks>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(_trainingSeries.Length);
        for (int i = 0; i < _trainingSeries.Length; i++) writer.Write(_numOps.ToDouble(_trainingSeries[i]));
        writer.Write(_scaleMean);
        writer.Write(_scaleStd);
    }

    /// <inheritdoc />
    protected override void DeserializeCore(BinaryReader reader)
    {
        int length = reader.ReadInt32();
        _trainingSeries = new Vector<T>(length);
        for (int i = 0; i < length; i++) _trainingSeries[i] = _numOps.FromDouble(reader.ReadDouble());
        _scaleMean = reader.ReadDouble();
        _scaleStd = reader.ReadDouble();
    }
}
