using AiDotNet.Optimizers;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements the Informer model for efficient long-sequence time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>The Long-Sequence Forecasting Problem:</b>
/// Traditional Transformer models achieve state-of-the-art results in many sequence modeling tasks,
/// but they struggle with long time series because self-attention has O(L^2) time and memory complexity.
/// For a sequence of 1000 time steps, vanilla attention requires 1 million operations per layer.
/// This makes long-horizon forecasting computationally prohibitive.
/// </para>
/// <para>
/// <b>The Informer Solution:</b>
/// Informer (Zhou et al., AAAI 2021) introduces three key innovations:
/// 1. ProbSparse Self-Attention (O(L log L) complexity)
/// 2. Self-Attention Distilling for sequence compression
/// 3. Generative-Style Decoder for parallel multi-step forecasting
/// </para>
/// <para>
/// This class forecasts a univariate series (the reference's <c>features='S'</c>) with the network the official code
/// builds (<see cref="InformerNetwork{T}"/>, shared with the Finance Informer and checked against Informer2020), and
/// trains it as the reference's experiment does. The temporal embedding needs timestamps, which the time-series
/// interface does not carry, so it is not used.
/// </para>
/// <para><b>For Beginners:</b> Informer makes transformers practical for long time series
/// forecasting. Regular transformers get very slow with long sequences because every time
/// step looks at every other time step. Informer speeds this up by only looking at the most
/// important connections (ProbSparse attention), compressing the sequence as it goes through
/// layers, and predicting all future values at once instead of one at a time.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create Informer model for efficient long-sequence time series forecasting
/// var options = new InformerOptions&lt;double&gt;();
///
/// // Prepare long-horizon time series data
/// var history = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
///     115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140 });
/// var trainingMatrix = new Matrix&lt;double&gt;(history.Length - 1, 1);
///
/// // Train using ProbSparse self-attention for O(L log L) efficiency
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new InformerModel&lt;double&gt;(options))
///     .Build(trainingMatrix, history.SubVector(1, history.Length - 1));
///
/// // Generate multi-step forecasts in parallel via generative decoder
/// var forecast = result.Predict(trainingMatrix);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting", "https://arxiv.org/abs/2012.07436", Year = 2021, Authors = "Haoyi Zhou, Shanghang Zhang, Jieqi Peng, Shuai Zhang, Jianxin Li, Hui Xiong, Wancai Zhang")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, DecayRate = 0.5, StepSize = 1,
                Schedule = LearningRateSchedulerType.Step,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Zhou et al. 2021, Sec. 4: the proposed methods are optimized with Adam, its "
                        + "learning rate starting from 1e-4 and decaying two times smaller every epoch.")]
public partial class InformerModel<T> : TimeSeriesModelBase<T>, ISupportsLossFunction<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Informer is a point forecaster trained with mean squared error (the reference's <c>loss='mse'</c>); any
    /// pointwise loss is meaningful.
    /// </remarks>
    public void SetLossFunction(ILossFunction<T> lossFunction) => ApplyLossFunction(lossFunction);

    private readonly InformerOptions<T> _options;
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();
    private readonly List<LayerBase<T>> _layers = new();
    private readonly InformerNetwork<T> _network;
    private readonly Random _random;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    // The reference's StandardScaler, fitted on the training series (mean and population standard deviation).
    private double _scaleMean;
    private double _scaleStd = 1.0;

    /// <summary>
    /// Initializes a new instance of the Informer model with the specified options.
    /// </summary>
    public InformerModel(InformerOptions<T>? options = null)
        : base(options ?? new InformerOptions<T>())
    {
        _options = (InformerOptions<T>)Options;
        var o = _options;
        if (o.LookbackWindow <= 0 || o.ForecastHorizon <= 0)
            throw new ArgumentException("LookbackWindow and ForecastHorizon must be positive.", nameof(options));
        if (o.LabelLength < 0 || o.LabelLength > o.LookbackWindow)
            throw new ArgumentException("LabelLength must be between 0 and LookbackWindow.", nameof(options));
        if (o.EmbeddingDim <= 0 || o.FeedForwardDim <= 0 || o.NumEncoderLayers <= 0 || o.NumDecoderLayers <= 0
            || o.NumAttentionHeads <= 0 || o.SamplingFactor <= 0)
            throw new ArgumentException("The Informer sizes must be positive.", nameof(options));
        if (o.Epochs <= 0 || o.BatchSize <= 0 || o.LearningRate <= 0)
            throw new ArgumentException("Epochs, BatchSize and LearningRate must be positive.", nameof(options));

        var seeds = InformerNetwork<T>.Seeds(RunSeed);
        _random = RandomHelper.CreateSeededRandom(seeds.Sampling);
        // Univariate forecasting (the reference's features='S'): one input channel, one output.
        _network = new InformerNetwork<T>(Engine, _layers, new InformerConfiguration(
            EncoderInputs: 1, DecoderInputs: 1, Outputs: 1, o.EmbeddingDim, o.NumAttentionHeads, o.NumEncoderLayers,
            o.NumDecoderLayers, o.FeedForwardDim, o.SamplingFactor, o.DropoutRate, o.Distil, o.Mix, o.Attention, o.UseGelu,
            TimeFeatures: 0, o.LabelLength, o.ForecastHorizon));
        _network.InitializeLikeReference(RandomHelper.CreateSeededRandom(seeds.Initialization));
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        for (int i = 0; i < _layers.Count; i++)
            RegisterParameterComponent($"informer.layer{i}", _layers[i]);
    }

    /// <summary>
    /// Trains the Informer as the reference's experiment does: the series is standardized with statistics of the
    /// training data, every window of LookbackWindow inputs and LabelLength + ForecastHorizon decoder steps is a
    /// sample, and Adam minimizes the MSE of the forecast over shuffled batches (the last, incomplete batch dropped),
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
        // It is rounded to T only once it is standardized.
        double[] detrended = RemoveFittedTrend(ArimaEstimation.ToDoubles(y));
        (_scaleMean, _scaleStd) = TimeSeriesEngineOps<double>.PopulationMeanStd(new Vector<double>(detrended));
        if (_scaleStd < 1e-12) _scaleStd = 1.0;
        // Every window of the scaled series: [samples, the history and then the target values of each sample].
        var series = Tensor<T>.FromVector(TimeSeriesEngineOps<T>.StandardizeInDouble(detrended, _scaleMean, _scaleStd));
        var windows = Engine.TensorUnfold(series, 0, lookback + horizon, 1);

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
                    step => _network.Forward(step, null, _network.DecoderInput(step), null, training: true, _random),
                    loss.ComputeTapeLoss, optimizer, extraParameters: parameters);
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

    // The unscaled forecast, ForecastHorizon values in double, of the steps after a history of raw values, the last LookbackWindow
    // of them; a shorter history is extended to the left by repeating its first value.
    private double[] ForecastFrom(Vector<T> history) => ForecastFrom(ArimaEstimation.ToDoubles(history), Math.Max(_trainingSeries.Length, history.Length));

    // The same for a history whose last value is at time `end - 1`, counted from the start of training.
    private double[] ForecastFrom(double[] history, int end)
        => ForecastFrom(history, new[] { 0 }, new[] { history.Length }, new[] { end });

    // The unscaled forecasts, ForecastHorizon values in double for each history in turn, of several histories in one forward pass. ProbSparse samples
    // one key set per forward, shared by the batch as in the reference, from the same inference seed, so each row
    // gets what it would get alone.
    // History b is values[firsts[b] .. ends[b]); its window is the last LookbackWindow of them, extended to the left
    // by repeating values[firsts[b]].
    // times[b] is the time of the first forecast step of history b, counted from the start of training: the fitted
    // trend of the history's times comes out before the network sees it, and that of the forecast
    // times go back onto the forecast.
    private double[] ForecastFrom(double[] values, int[] firsts, int[] ends, int[] times)
    {
        int lookback = _options.LookbackWindow, count = ends.Length, horizon = _options.ForecastHorizon;
        var observed = new double[count * lookback];
        for (int b = 0; b < count; b++)
        {
            if (ends[b] <= firsts[b]) throw new ArgumentException("Informer needs at least one observed value to forecast from.");
            for (int t = 0; t < lookback; t++)
            {
                int index = Math.Max(firsts[b], ends[b] - lookback + t);
                observed[b * lookback + t] = values[index] - TrendOffsetAt(times[b] - (ends[b] - index));
            }
        }
        var window = Tensor<T>.FromVector(
            TimeSeriesEngineOps<T>.StandardizeInDouble(observed, _scaleMean, _scaleStd), new[] { count, lookback, 1 });
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var forecast = _network.Forward(window, null, _network.DecoderInput(window), null, training: false,
            InformerNetwork<T>.InferenceRandom(RunSeed));
        double[] unscaled = TimeSeriesEngineOps<T>.DestandardizeInDouble(forecast.Contiguous().ToVector(), _scaleStd, _scaleMean);
        for (int b = 0; b < count; b++)
            for (int h = 0; h < horizon; h++) unscaled[b * horizon + h] += TrendOffsetAt(times[b] + h);
        return unscaled;
    }

    // The first of the ForecastHorizon steps of every history's forecast.
    private double[] FirstSteps(double[] forecasts)
        => forecasts.Where((_, i) => i % _options.ForecastHorizon == 0).ToArray();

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
        double[] series = ArimaEstimation.ToDoubles(_trainingSeries);

        // Nothing precedes the first observation: it gets the mean of the training series.
        T first = GuardPrediction(_numOps.FromDouble(series.Average()));
        if (input.Columns != 1 && n == trained)
        {
            // As many rows as training observations, of several columns: the training observations, each
            // predicted from the window of observations before it exactly as PredictSingle predicts that
            // window on its own (a window given without a time is taken to end where training ended).
            if (n == 1) return new Vector<T>(new[] { first });
            int[] rowEnds = Enumerable.Range(1, n - 1).ToArray();
            var inSample = ForecastFrom(series, new int[n - 1], rowEnds, Enumerable.Repeat(trained, n - 1).ToArray());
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
            return ArimaEstimation.ToVector<T>(FirstSteps(ForecastFrom(ArimaEstimation.ToDoubles(input.ToRowVector()), firsts, ends, times)));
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
            T[] steps = GuardPredictions(FirstSteps(ForecastFrom(series, new int[inside.Length], inside, inside))).ToArray();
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
        double[] extended = ArimaEstimation.ToDoubles(history);
        while (extended.Length - history.Length < steps)
        {
            double[] forecast = GuardInDouble(ForecastFrom(extended, EndOf(history.Length) + extended.Length - history.Length));
            extended = extended.Concat(forecast.Take(steps - (extended.Length - history.Length))).ToArray();
        }

        return GuardPredictions(extended.Skip(history.Length).ToArray());
    }

    /// <summary>
    /// Predicts the value after the given history (its last LookbackWindow values).
    /// </summary>
    public override T PredictSingle(Vector<T> input) => _numOps.FromDouble(ForecastFrom(input)[0]);

    /// <summary>
    /// Forecasts the ForecastHorizon values after the given history in one forward pass of the generative decoder.
    /// </summary>
    public Vector<T> ForecastHorizon(Vector<T> input)
    {
        return ArimaEstimation.ToVector<T>(ForecastFrom(input));
    }

    /// <inheritdoc />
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
                ["Attention"] = o.Attention.ToString(),
                ["SamplingFactor"] = o.SamplingFactor,
                ["Distil"] = o.Distil,
            }
        };
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new InformerModel<T>(new InformerOptions<T>(_options));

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
