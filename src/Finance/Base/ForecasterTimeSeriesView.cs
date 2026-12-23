using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors;
using AiDotNet.TimeSeries;
using Newtonsoft.Json;

namespace AiDotNet.Finance.Base;

/// <summary>
/// A neural forecaster as a time-series model on tables: <see cref="ForecastingModelBase{T}.AsTimeSeriesModel"/>.
/// </summary>
/// <remarks>
/// Unless the network reads raw values, the series is taken less its fitted trend, standardized with the mean and population standard deviation of the
/// training series, and cut into every window of the network's input length plus its horizon. The network trains on them
/// with its own optimizer, schedule, epochs and batch size, and forecasts are mapped back.
/// </remarks>
internal sealed partial class ForecasterTimeSeriesView<T> : TimeSeriesModelBase<T>, IQuantileTimeSeriesModel<T>, IDirectFitModel,
    ISupportsLossFunction<T>
{
    private const int WindowsPerBatch = 256;

    private ForecastingModelBase<T>? _network;
    private Vector<T> _series = Vector<T>.Empty();
    private double _mean;
    private double _deviation = 1.0;
    private ForecastSamplingOptions _sampling = new();

    /// <summary>For loading a saved model: the network comes from the saved data.</summary>
    public ForecasterTimeSeriesView()
        : base(new TimeSeriesRegressionOptions<T>())
    {
    }

    /// <param name="network">The forecaster this is a view of. Training the view trains it.</param>
    /// <param name="options">The settings that apply to the series rather than the network.</param>
    public ForecasterTimeSeriesView(ForecastingModelBase<T> network, TimeSeriesRegressionOptions<T> options)
        : base(options)
    {
        if (network.NumFeatures != 1)
            throw new NotSupportedException(
                $"A time-series table holds one series, and {network.GetType().Name} is set up for {network.NumFeatures}. " +
                "Create it with one feature, or train it on tensors.");
        var defaults = new TimeSeriesRegressionOptions<T>();
        if (options.LagOrder != defaults.LagOrder || options.LossFunction is not null)
            throw new ArgumentException(
                $"{nameof(options.LagOrder)} and {nameof(options.LossFunction)} do not apply here: " +
                "the network sets its own input length and loss.", nameof(options));
        if (network.ReadsRawValues && options.Trend is not (AiDotNet.Enums.AutoRegressiveTrend.Auto or AiDotNet.Enums.AutoRegressiveTrend.None))
            throw new ArgumentException(
                $"{network.GetType().Name} reads the raw series, so {nameof(options.Trend)} = {options.Trend} would have no " +
                "effect. Set the trend on the network's own options.", nameof(options));
        if (options.SeasonalPeriod != defaults.SeasonalPeriod
            && (network.ReadsRawValues || options.Trend == AiDotNet.Enums.AutoRegressiveTrend.None))
            throw new ArgumentException(
                $"{nameof(options.SeasonalPeriod)} only helps to fit the trend, and here no trend is taken out of the series.",
                nameof(options));
        _network = network;
    }

    private ForecastingModelBase<T> Network => _network
        ?? throw new InvalidOperationException("This time-series model holds no network yet: load a saved one first.");

    private int Lookback => Network.SequenceLength;

    private int Horizon => Network.PredictionHorizon;

    /// <inheritdoc/>
    [JsonIgnore]
    public IReadOnlyList<double> QuantileLevels => _network?.ForecastQuantileLevels ?? Array.Empty<double>();

    /// <inheritdoc/>
    [JsonIgnore]
    public ForecastSamplingOptions ForecastSampling
    {
        get => _sampling;
        set => _sampling = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <inheritdoc/>
    public void SetLossFunction(ILossFunction<T> lossFunction) => Network.SetLossFunction(lossFunction);

    /// <summary>
    /// Always: <c>Train</c> runs all of the network's epochs with its own optimizer, so an outer one must not replace it.
    /// </summary>
    [JsonIgnore]
    public bool FitsInTrain => true;

    /// <summary>The notice that training uses a general default length, or null when a length is set or recorded.</summary>
    [JsonIgnore]
    internal string? DefaultLengthNotice
    {
        get
        {
            if (PaperOptimizerFactory.Find(Network) is { Epochs: > 0 } or { TrainingSteps: > 0 }) return null;
            var options = ((IOwnTrainingSetup<T>)Network).ResolveTrainingOptimizer().GetOptions();
            return options.ConfiguredMaxIterations is null
                ? AiModelBuilder<T, Matrix<T>, Vector<T>>.DefaultLengthNotice(Network, options.MaxIterations)
                : null;
        }
    }

    /// <summary>Whether <c>Train</c> gives that notice itself; the builder turns it off after giving it.</summary>
    [JsonIgnore]
    internal bool ReportsDefaultLength { get; set; } = true;

    protected override void ValidateTrainingInputs(Matrix<T> x, Vector<T> y)
    {
        base.ValidateTrainingInputs(x, y);
        if (y.Length < Lookback + Horizon)
            throw new ArgumentException(
                $"Training takes at least {Lookback + Horizon} observations (the input length plus the horizon), got {y.Length}.",
                nameof(y));

        // Layers that size themselves on their first input must do so before training opens its arena, whose memory is
        // reused after every step.
        Network.Forecast(new Tensor<T>(new[] { 1, Lookback, 1 }));
    }

    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        int lookback = Lookback, horizon = Horizon, samples = y.Length - lookback - horizon + 1;
        _series = y.Clone();
        ModelParameters = new Vector<T>(1);

        Vector<T> prepared = y;
        (_mean, _deviation) = (0.0, 1.0);
        if (Network.ReadsRawValues)
        {
            KeepSeriesAsIs();
        }
        else
        {
            prepared = ArimaEstimation.ToVector<T>(RemoveFittedTrend(ArimaEstimation.ToDoubles(y)));
            (_mean, _deviation) = TimeSeriesEngineOps<T>.PopulationMeanStd(prepared);
            if (_deviation < 1e-12) _deviation = 1.0;
        }

        var windows = Engine.TensorUnfold(Scale(Tensor<T>.FromVector(prepared)), 0, lookback + horizon, 1);

        if (ReportsDefaultLength && DefaultLengthNotice is { } notice)
            System.Diagnostics.Trace.TraceWarning("[AiDotNet] " + notice);
        IOwnTrainingSetup<T> network = Network;
        var optimizer = network.ResolveTrainingOptimizer().GetOptions();
        var recipe = PaperOptimizerFactory.Find(Network);
        int epochs = optimizer.ConfiguredMaxIterations ?? (recipe is { Epochs: > 0 } ? recipe.Epochs : optimizer.MaxIterations);
        int batchSize = Math.Min(samples, (optimizer as AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>)?.BatchSize ?? 32);
        long stepsLeft = optimizer.ConfiguredMaxIterations is null && recipe is { Epochs: <= 0, TrainingSteps: > 0 }
            ? recipe.TrainingSteps
            : long.MaxValue;
        if (stepsLeft != long.MaxValue) epochs = int.MaxValue;

        // Early stopping leaves the epoch with the lowest loss, not the ones it waited through.
        byte[]? best = null;
        double bestLoss = double.PositiveInfinity;
        bool lastIsBest = true;
        var random = RandomHelper.CreateSeededRandom(SeedOr(1));
        var order = Enumerable.Range(0, samples).ToArray();
        try
        {
            for (int epoch = 0; epoch < epochs && stepsLeft > 0; epoch++)
            {
                for (int i = samples - 1; i > 0; i--)
                {
                    int j = random.Next(i + 1);
                    (order[i], order[j]) = (order[j], order[i]);
                }

                double lossSum = 0;
                int batches = 0;
                // The last windows of an epoch that do not fill a batch wait for a later one, as in the reference trainers.
                for (int start = 0; start + batchSize <= samples && stepsLeft > 0; start += batchSize, stepsLeft--)
                {
                    TrainingCancellationToken.ThrowIfCancellationRequested();
                    var rows = new Tensor<int>(new[] { batchSize }, new Vector<int>(new ArraySegment<int>(order, start, batchSize)));
                    var picked = Engine.TensorIndexSelect(windows, rows, 0);
                    var history = Engine.TensorSlice(picked, new[] { 0, 0 }, new[] { batchSize, lookback });
                    var target = Engine.TensorSlice(picked, new[] { 0, lookback }, new[] { batchSize, horizon });
                    Network.Train(
                        Engine.Reshape(history, new[] { batchSize, lookback, 1 }), Engine.Reshape(target, new[] { batchSize, horizon, 1 }));
                    lossSum += NumOps.ToDouble(network.GetLastLoss());
                    batches++;
                }

                T loss = NumOps.FromDouble(lossSum / batches);
                network.EndTrainingEpoch(loss);
                if (Options.UseEarlyStopping)
                {
                    lastIsBest = lossSum / batches < bestLoss;
                    if (lastIsBest)
                    {
                        bestLoss = lossSum / batches;
                        best = SaveNetwork();
                    }
                }

                if (!ReportEpoch(epoch, epochs == int.MaxValue ? 0 : epochs, loss)) break;
            }
        }
        finally
        {
            if (best is not null && !lastIsBest) LoadNetwork(best);
            Network.SetTrainingMode(false);
        }
    }

    private Tensor<T> Scale(Tensor<T> values)
        => Engine.TensorDivideScalar(Engine.TensorSubtractScalar(values, NumOps.FromDouble(_mean)), NumOps.FromDouble(_deviation));

    private Tensor<T> Unscale(Tensor<T> values)
        => Engine.TensorAddScalar(Engine.TensorMultiplyScalar(values, NumOps.FromDouble(_deviation)), NumOps.FromDouble(_mean));

    /// <summary>
    /// The forecasts after several histories, <c>[histories, horizon, outputs]</c> in the units of the series. History b is
    /// <c>values[firsts[b] .. ends[b])</c>; one shorter than the input length is filled on the left with its first value,
    /// or with NaN for a network that reads missing values.
    /// <c>times[b]</c> is the time of its first forecast step, counted from the start of training.
    /// </summary>
    private double[][][] ForecastAfter(Vector<T> values, int[] firsts, int[] ends, int[] times, double[]? levels)
    {
        int lookback = Lookback, horizon = Horizon;
        bool marksMissing = Network.ReadsMissingValues;
        var source = Tensor<T>.FromVector(values);
        var result = new double[ends.Length][][];
        for (int start = 0; start < ends.Length; start += WindowsPerBatch)
        {
            int count = Math.Min(WindowsPerBatch, ends.Length - start);
            var positions = new int[count * lookback];
            var removed = new double[count * lookback];
            for (int b = 0; b < count; b++)
            {
                int first = firsts[start + b], end = ends[start + b];
                if (end <= first) throw new ArgumentException("A forecast needs at least one observed value.");
                for (int t = 0; t < lookback; t++)
                {
                    int index = Math.Max(first, end - lookback + t);
                    positions[b * lookback + t] = index;
                    removed[b * lookback + t] = marksMissing && end - lookback + t < first
                        ? double.NaN
                        : TrendOffsetAt(times[start + b] - (end - index));
                }
            }

            var gathered = Engine.TensorIndexSelect(source, new Tensor<int>(new[] { positions.Length }, new Vector<int>(positions)), 0);
            var window = Scale(Engine.TensorSubtract(gathered, Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(removed))));
            var forecast = Network.Forecast(Engine.Reshape(window, new[] { count, lookback, 1 }), levels);
            int outputs = forecast.Length / (count * horizon);
            if (outputs == 0 || forecast.Length != count * horizon * outputs || levels is not null && outputs != levels.Length)
                throw new InvalidOperationException(
                    $"{Network.GetType().Name} forecast {forecast.Length} values for {count} windows of {horizon} steps.");
            double[] numbers = ArimaEstimation.ToDoubles(Unscale(Engine.Reshape(forecast, new[] { forecast.Length })).ToVector());
            for (int b = 0; b < count; b++)
            {
                var steps = new double[horizon][];
                for (int h = 0; h < horizon; h++)
                {
                    double trend = TrendOffsetAt(times[start + b] + h);
                    steps[h] = new double[outputs];
                    for (int o = 0; o < outputs; o++) steps[h][o] = numbers[(b * horizon + h) * outputs + o] + trend;
                }

                result[start + b] = steps;
            }
        }

        return result;
    }

    // The point forecast among a step's outputs: the only one, or a quantile forecaster's level nearest the median.
    private double Point(double[] outputs)
    {
        if (outputs.Length == 1) return outputs[0];
        if (outputs.Length != QuantileLevels.Count)
            throw new InvalidOperationException(
                $"{Network.GetType().Name} forecasts {outputs.Length} values per step, which is neither one nor one per quantile level.");
        return outputs[Enumerable.Range(0, outputs.Length).OrderBy(i => Math.Abs(QuantileLevels[i] - 0.5)).First()];
    }

    private void RequireTrained()
    {
        // Without training the trend is zero and the scale one, so the network gets the raw history.
        if (_series.Length == 0 && !Network.ForecastsWithoutTraining)
            throw new InvalidOperationException("The model must be trained before forecasting.");
    }

    private Vector<T> Guarded(double[] values) => GuardPredictions(Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(values)));

    /// <inheritdoc/>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        if (history.Length == 0) throw new ArgumentException("The history must hold at least one value.", nameof(history));
        if (steps < 1) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        RequireTrained();
        return Guarded(Continue(history, steps));
    }

    private double[] Continue(Vector<T> history, int steps)
    {
        int end = EndOf(history.Length);
        var forecast = new List<double>();
        var extended = history;
        while (forecast.Count < steps)
        {
            double[] next = Array.ConvertAll(
                ForecastAfter(extended, new[] { 0 }, new[] { extended.Length }, new[] { end + forecast.Count }, null)[0], Point);
            forecast.AddRange(next);
            extended = Vector<T>.Concatenate(extended, ArimaEstimation.ToVector<T>(next));
        }

        return forecast.Take(steps).ToArray();
    }

    /// <inheritdoc/>
    public override T PredictSingle(Vector<T> input) => Forecast(input, 1)[0];

    /// <inheritdoc/>
    /// <remarks>
    /// One column asks about times: inside training each gets the forecast from the values before it, past the end the
    /// continued forecast. With several columns, as many rows as training had are its observations; otherwise each row is
    /// a history of its own that ends where training ended.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
        => input is null
            ? throw new ArgumentNullException(nameof(input))
            : input.Rows == 0
                ? new Vector<T>(0)
                : Guarded(Array.ConvertAll(ForecastRows(input, null, null), Point));

    /// <inheritdoc/>
    public Matrix<T> PredictQuantiles(Matrix<T> input, double[]? quantiles = null)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int[] requested = Requested(quantiles);
        return ToMatrix(ForecastRows(input, QuantileLevels.ToArray(), ForecastSampling), requested);
    }

    /// <inheritdoc/>
    public Matrix<T> ForecastQuantiles(
        Vector<T> history, int steps, double[]? quantiles = null, ForecastSamplingOptions? sampling = null)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        if (history.Length == 0) throw new ArgumentException("The history must hold at least one value.", nameof(history));
        if (steps < 1) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        int[] requested = Requested(quantiles);
        RequireTrained();
        return ToMatrix(ContinueQuantiles(history, steps, QuantileLevels.ToArray(), sampling ?? ForecastSampling), requested);
    }

    // Each step's quantiles at every level of the model, after a history that starts where training started.
    private double[][] ContinueQuantiles(Vector<T> history, int steps, double[] levels, ForecastSamplingOptions sampling)
    {
        int end = EndOf(history.Length), kept = Math.Min(history.Length, Lookback);
        double[] recent = ArimaEstimation.ToDoubles(history.GetSubVector(history.Length - kept, kept));
        double[][] own = ForecastAfter(history, new[] { 0 }, new[] { history.Length }, new[] { end }, levels)[0];
        return ForecastPathSampler.Forecast(own, levels, Enumerable.Range(0, levels.Length).ToArray(), steps, sampling, drawn =>
        {
            int length = recent.Length + drawn[0].Length;
            double[] values = drawn.SelectMany(path => recent.Concat(path)).ToArray();
            var firsts = Enumerable.Range(0, drawn.Length).Select(i => i * length).ToArray();
            var forecasts = ForecastAfter(
                ArimaEstimation.ToVector<T>(values), firsts, Array.ConvertAll(firsts, first => first + length),
                Enumerable.Repeat(end + drawn[0].Length, drawn.Length).ToArray(), levels);
            return Array.ConvertAll(forecasts, horizon => horizon[0]);
        });
    }

    // Each row's forecast: the network's outputs without levels, one value per level with them.
    private double[][] ForecastRows(Matrix<T> input, double[]? levels, ForecastSamplingOptions? sampling)
    {
        RequireTrained();
        int rows = input.Rows, trained = _series.Length;
        if (rows == 0) return Array.Empty<double[]>();
        if (trained == 0 && input.Columns == 1)
            throw new InvalidOperationException(
                "One column asks about times of the training series, and the model was not trained. Use Forecast(history, steps).");
        if (input.Columns != 1 && rows != trained)
        {
            int columns = input.Columns;
            var starts = Enumerable.Range(0, rows).Select(i => i * columns).ToArray();
            var forecasts = ForecastAfter(
                input.ToRowVector(), starts, Array.ConvertAll(starts, start => start + columns),
                Enumerable.Repeat(EndOf(columns), rows).ToArray(), levels);
            return Array.ConvertAll(forecasts, horizon => horizon[0]);
        }

        int[] positions = input.Columns == 1 ? ForecastPositions(input, trained) : Enumerable.Range(0, rows).ToArray();
        int[] inside = positions.Where(position => position > 0 && position < trained).Distinct().ToArray();
        var oneStep = new Dictionary<int, double[]>();
        if (inside.Length > 0)
        {
            var forecasts = ForecastAfter(_series, new int[inside.Length], inside, inside, levels);
            for (int i = 0; i < inside.Length; i++) oneStep[inside[i]] = forecasts[i][0];
        }

        int beyond = positions.Max() - trained + 1;
        double[][] ahead = beyond <= 0
            ? Array.Empty<double[]>()
            : levels is null || sampling is null
                ? Array.ConvertAll(Continue(_series, beyond), value => new[] { value })
                : ContinueQuantiles(_series, beyond, levels, sampling);
        return Array.ConvertAll(positions, position =>
            position >= trained ? ahead[position - trained] : position > 0 ? oneStep[position] : BeforeAnyValue(levels));
    }

    // Nothing precedes the first observation: it gets the mean, or the quantiles, of the training series.
    private double[] BeforeAnyValue(double[]? levels)
    {
        double[] sorted = ArimaEstimation.ToDoubles(_series);
        if (levels is null) return new[] { sorted.Average() };
        Array.Sort(sorted);
        return Array.ConvertAll(levels, level => ForecastPathSampler.Empirical(sorted, level));
    }

    // The positions of the requested levels among the model's.
    private int[] Requested(double[]? quantiles)
    {
        var levels = QuantileLevels;
        if (levels.Count == 0)
            throw new NotSupportedException(
                $"{Network.GetType().Name} is set up for point forecasts, so it has no quantiles to give. " +
                "Use a model trained on quantile levels.");
        if (quantiles is null) return Enumerable.Range(0, levels.Count).ToArray();
        return Array.ConvertAll(quantiles, wanted =>
        {
            for (int i = 0; i < levels.Count; i++)
                if (Math.Abs(levels[i] - wanted) < 1e-9) return i;
            throw new NotSupportedException(
                $"{Network.GetType().Name} was trained on the quantile levels {string.Join(", ", levels)}, not {wanted}.");
        });
    }

    private Matrix<T> ToMatrix(double[][] rows, int[] columns)
    {
        var matrix = new Matrix<T>(rows.Length, columns.Length);
        if (rows.Length == 0 || columns.Length == 0) return matrix;
        Vector<T> guarded = Guarded(rows.SelectMany(row => columns.Select(column => row[column])).ToArray());
        for (int r = 0; r < rows.Length; r++)
            for (int c = 0; c < columns.Length; c++)
                matrix[r, c] = guarded[r * columns.Length + c];
        return matrix;
    }

    /// <inheritdoc/>
    public override Vector<T> GetParameters() => Network.GetParameters();

    /// <inheritdoc/>
    public override void SetParameters(Vector<T> parameters) => Network.SetParameters(parameters);

    /// <inheritdoc/>
    public override long ParameterCount => _network?.ParameterCount ?? 0;

    /// <inheritdoc/>
    public override IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks() => Network.GetParameterStateChunks();

    /// <inheritdoc/>
    public override IEnumerable<Tensor<T>> GetParameterChunks() => Network.GetParameterChunks();

    /// <inheritdoc/>
    public override void SetParameterChunks(IEnumerable<Tensor<T>> chunks) => Network.SetParameterChunks(chunks);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => _network?.GetModelMetadata() ?? new ModelMetadata<T>();

    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new ForecasterTimeSeriesView<T>(
            Network.Clone() as ForecastingModelBase<T>
                ?? throw new InvalidOperationException($"The clone of {Network.GetType().Name} is not a forecaster."),
            new TimeSeriesRegressionOptions<T>(Options))
        {
            // Shares custom tails, which a saved copy holds by name only.
            _sampling = new ForecastSamplingOptions(_sampling),
            ReportsDefaultLength = ReportsDefaultLength,
        };

    private byte[] SaveNetwork()
    {
        using (ModelPersistenceGuard.InternalOperation()) return Network.Serialize();
    }

    private void LoadNetwork(byte[] saved)
    {
        using (ModelPersistenceGuard.InternalOperation()) Network.Deserialize(saved);
    }

    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(_network is not null);
        if (_network is null) return;
        var type = _network.GetType();
        writer.Write((type.IsGenericType ? type.GetGenericTypeDefinition() : type).FullName ?? type.Name);
        byte[] network = SaveNetwork();
        writer.Write(network.Length);
        writer.Write(network);
        writer.Write((int)Options.Trend);
        writer.Write(_series.Length);
        foreach (double value in ArimaEstimation.ToDoubles(_series)) writer.Write(value);
        writer.Write(_mean);
        writer.Write(_deviation);
        writer.Write(_sampling.Samples);
        writer.Write(_sampling.Seed.HasValue);
        writer.Write(_sampling.Seed ?? 0);
        writer.Write(_sampling.Interpolation is { } interpolation ? (int)interpolation : -1);
        writer.Write(_sampling.MaxPathsPerBatch);
        WriteTail(writer, _sampling.LowerTail);
        WriteTail(writer, _sampling.UpperTail);
    }

    protected override void DeserializeCore(BinaryReader reader)
    {
        if (!reader.ReadBoolean()) return;
        string name = reader.ReadString();
        byte[] network = reader.ReadBytes(reader.ReadInt32());
        if (_network is null)
        {
            Type type = ModelTypeRegistry.Resolve(name)
                ?? throw new InvalidDataException($"The saved model holds a {name}, which is not a known model type.");
            _network = ModelTypeRegistry.CreateInstance<T>(type) as ForecastingModelBase<T>
                ?? throw new InvalidDataException($"The saved model holds a {name}, which is not a forecaster.");
        }

        using (SerializedArchitectureAdoption.Begin()) LoadNetwork(network);
        Options.Trend = (AiDotNet.Enums.AutoRegressiveTrend)reader.ReadInt32();
        var series = new double[reader.ReadInt32()];
        for (int i = 0; i < series.Length; i++) series[i] = reader.ReadDouble();
        _series = ArimaEstimation.ToVector<T>(series);
        _mean = reader.ReadDouble();
        _deviation = reader.ReadDouble();

        var sampling = new ForecastSamplingOptions { Samples = reader.ReadInt32() };
        bool seeded = reader.ReadBoolean();
        int seed = reader.ReadInt32();
        if (seeded) sampling.Seed = seed;
        int interpolation = reader.ReadInt32();
        if (interpolation >= 0) sampling.Interpolation = (AiDotNet.Enums.QuantileInterpolation)interpolation;
        sampling.MaxPathsPerBatch = reader.ReadInt32();
        sampling.LowerTail = ReadTail(reader, _sampling.LowerTail);
        sampling.UpperTail = ReadTail(reader, _sampling.UpperTail);
        _sampling = sampling;
    }

    private static void WriteTail(BinaryWriter writer, ForecastTailOptions? tail)
    {
        writer.Write(tail is not null);
        if (tail is null) return;
        writer.Write((int)tail.Kind);
        writer.Write(tail.DegreesOfFreedom ?? double.NaN);
        writer.Write(tail.Shape ?? double.NaN);
        // The name only: a file must not decide which of the user's classes runs.
        writer.Write(tail.CustomTail?.GetType().Name ?? tail.SavedCustomTail ?? string.Empty);
    }

    private static ForecastTailOptions? ReadTail(BinaryReader reader, ForecastTailOptions? current)
    {
        if (!reader.ReadBoolean()) return null;
        var tail = new ForecastTailOptions { Kind = (AiDotNet.Enums.ForecastTailKind)reader.ReadInt32() };
        double degrees = reader.ReadDouble(), shape = reader.ReadDouble();
        if (!double.IsNaN(degrees)) tail.DegreesOfFreedom = degrees;
        if (!double.IsNaN(shape)) tail.Shape = shape;
        string custom = reader.ReadString();
        if (custom.Length > 0)
        {
            tail.SavedCustomTail = custom;
            // A clone already shares the instance.
            if (current?.CustomTail is { } instance && instance.GetType().Name == custom) tail.CustomTail = instance;
        }

        return tail;
    }
}
