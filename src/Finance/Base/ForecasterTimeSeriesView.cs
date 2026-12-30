using AiDotNet.Attributes;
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
/// training series, and cut into every window of the network's input length plus its horizon. With
/// <see cref="AiDotNet.Enums.ForecastTarget.ChangeFromLastValue"/> each window is taken less the last value of its history instead, and
/// divided by the usual size of what is left. The network trains on the windows
/// with its own optimizer, schedule, epochs and batch size, and forecasts are mapped back. A saved view contains the training
/// series and covariates, because its forecasts continue them.
/// </remarks>
[ModelMetadataExempt]
internal sealed partial class ForecasterTimeSeriesView<T> : TimeSeriesModelBase<T>, IQuantileTimeSeriesModel<T>, IDirectFitModel,
    ISupportsLossFunction<T>
{
    private const int WindowsPerBatch = 256;

    // The network is the one parameter component, so the parameters of the view are the network's.
    private ForecastingModelBase<T>? _network;

    // Training data, not parameters. The view saves and loads it itself, with the network.
    [Scratch]
    private Vector<T> _series = Vector<T>.Empty();
    private double _mean;
    private double _deviation = 1.0;
    private ForecastSamplingOptions _sampling = new();
    // The covariates of training [observations, covariates] as the network reads them, and what standardized them (one row
    // of means, one of deviations).
    [Scratch]
    private Matrix<T> _covariates = new(0, 0);
    private double[] _covariateMeans = Array.Empty<double>();
    private double[] _covariateDeviations = Array.Empty<double>();
    private int _trainedLength;

    // One fit's extra data: the training series with the rows that follow it, on which the passes are compared, or the
    // number of passes to train for.
    [Scratch]
    private Matrix<T>? _followedCovariates;
    [Scratch]
    private Vector<T>? _followedSeries;
    [Scratch]
    private bool _startsOverLater;
    [Scratch]
    private int? _passes;
    [Scratch]
    private int? _bestPass;
    // The network before a fit that only chooses the passes.
    [Scratch]
    private AiDotNet.Training.TrainedStateCopy<T>? _untrained;

    /// <summary>For loading a saved model: the network comes from the saved data.</summary>
    public ForecasterTimeSeriesView()
        : base(new TimeSeriesRegressionOptions<T>())
    {
    }

    /// <param name="network">The forecaster this is a view of. Training the view trains it.</param>
    /// <param name="options">The settings that apply to the series rather than the network.</param>
    public ForecasterTimeSeriesView(ForecastingModelBase<T> network, TimeSeriesRegressionOptions<T> options)
        : base(ForNetwork(network, options))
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
        if (options.IncludeTrend != defaults.IncludeTrend)
            throw new ArgumentException(
                $"{nameof(options.IncludeTrend)} does not apply here; set {nameof(options.Trend)} to None to leave the trend in the series.",
                nameof(options));
        if (options.NumFeatures != defaults.NumFeatures || options.AutocorrelationCorrection != defaults.AutocorrelationCorrection
            || options.ModelType != defaults.ModelType || options.DecompositionMethod is not null || options.UseIntercept != defaults.UseIntercept)
            throw new ArgumentException(
                $"{nameof(options.NumFeatures)}, {nameof(options.AutocorrelationCorrection)}, {nameof(options.ModelType)}, " +
                $"{nameof(options.DecompositionMethod)} and {nameof(options.UseIntercept)} are settings of statistical models and have " +
                "no effect on a neural forecaster.", nameof(options));
        if (network.ReadsRawValues && options.Trend is not (AiDotNet.Enums.AutoRegressiveTrend.Auto or AiDotNet.Enums.AutoRegressiveTrend.None))
            throw new ArgumentException(
                $"{network.GetType().Name} reads the raw series, so {nameof(options.Trend)} = {options.Trend} would have no " +
                "effect. Leave it at Auto.", nameof(options));
        if (network.ReadsRawValues && LearnsChanges)
            throw new ArgumentException(
                $"{network.GetType().Name} reads and forecasts the raw series, so it cannot learn " +
                $"{nameof(options.Target)} = {Options.Target}.", nameof(options));
        if (options.SeasonalPeriod != defaults.SeasonalPeriod
            && (network.ReadsRawValues || options.Trend == AiDotNet.Enums.AutoRegressiveTrend.None))
            throw new ArgumentException(
                $"{nameof(options.SeasonalPeriod)} only helps to fit the trend, and here no trend is taken out of the series.",
                nameof(options));
        if (options.ForecastSampling is not null)
        {
            options.ForecastSampling.Validate();
            if (network.ForecastQuantileLevels.Count == 0)
                throw new InvalidOperationException(
                    $"ForecastSampling requires a model that forecasts quantiles, used through AsTimeSeriesModel(); the " +
                    $"configured model is {network.GetType().Name}.");
            _sampling = new ForecastSamplingOptions(options.ForecastSampling);
        }
        _network = network;
    }

    // The view shuffles training windows. Unless the caller gives that shuffle its own seed,
    // use the network's recorded run seed so a seeded model can reproduce the entire fit. The target is the network's own
    // unless the caller chose one.
    private static TimeSeriesRegressionOptions<T> ForNetwork(ForecastingModelBase<T> network, TimeSeriesRegressionOptions<T> options)
        => new(options)
        {
            Seed = options.Seed ?? network.UsedSeed,
            Target = options.ConfiguredTarget ?? network.SeriesTarget,
        };

    private protected override bool LearnsOtherTargets => true;

    private bool LearnsChanges => Options.Target == AiDotNet.Enums.ForecastTarget.ChangeFromLastValue;

    // The parameter generator excludes nested NeuralNetworkBase instances. The live accessor
    // also covers a network installed later by DeserializeCore, which owns its architecture.
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent("forecaster.network",
            new AiDotNet.Models.Parameters.ComponentAccessorParameterSource<T>(() => _network, optional: true));
    }

    [ParameterAlias(nameof(_network))]
    /// <summary>The optimizer that trains the network.</summary>
    internal IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> TrainingOptimizer => ((IOwnTrainingSetup<T>)Network).ResolveTrainingOptimizer();

    private ForecastingModelBase<T> Network => _network
        ?? throw new InvalidOperationException("This time-series model holds no network yet: load a saved one first.");

    private int Lookback => Network.SequenceLength;

    private int Horizon => Network.PredictionHorizon;

    /// <summary>The covariates the network reads per step, beside the age.</summary>
    [JsonIgnore]
    internal int CovariateCount => _network?.CovariateCount ?? 0;

    private bool ReadsColumns => Network.ReadsAge || CovariateCount > 0;

    // Standardized covariates by time: row r of Rows is time First + r.
    private sealed record KnownCovariates(Matrix<T> Rows, int First);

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

        if (CovariateCount > 0 && (x.Rows != y.Length || x.Columns != CovariateCount))
            throw new ArgumentException(
                $"{Network.GetType().Name} reads {CovariateCount} covariates, so training takes a [{y.Length}, {CovariateCount}] " +
                $"matrix of them, one row per observation; it got [{x.Rows}, {x.Columns}].", nameof(x));

        // Layers that size themselves on their first input must do so before training opens its arena, whose memory is
        // reused after every step.
        using (Network.EnterTimeSeriesViewScope(Options.MaxPredictionAbsValue))
        {
            Network.Forecast(new Tensor<T>(ReadsColumns
                ? new[] { 1, Lookback + Horizon, 1 + (Network.ReadsAge ? 1 : 0) + CovariateCount }
                : new[] { 1, Lookback, 1 }));
        }
    }

    /// <summary>The pass, counted from 1, after which the last fit did best on the rows that followed its own.</summary>
    [JsonIgnore]
    internal int? BestPass => _bestPass;

    /// <summary>
    /// Makes the next <c>Train</c> keep the pass that does best on the rows after its own.
    /// <paramref name="series"/> starts with the training series and goes on past it; without one the passes are not
    /// compared on later rows. Either way <see cref="StartOver"/> can follow.
    /// </summary>
    internal void CompareNextFitOn(Matrix<T>? covariates, Vector<T>? series)
        => (_followedCovariates, _followedSeries, _startsOverLater) = (covariates, series, true);

    /// <summary>Makes the next <c>Train</c> start from the network the last fit started from, for this many passes.</summary>
    internal void StartOver(int passes) => _passes = passes;

    /// <summary>Gives up the way back to the network the last fit started from.</summary>
    internal void KeepFit() => _untrained = null;

    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        var (covariates, series, passes) = (_followedCovariates, _followedSeries, _passes);
        bool startsOver = _startsOverLater;
        (_followedCovariates, _followedSeries, _passes, _startsOverLater) = (null, null, null, false);
        int learned = y.Length - Math.Max(Horizon, y.Length / 5);
        if (startsOver || passes is not null || !Options.UseEarlyStopping || learned < Lookback + Horizon)
        {
            // A series too short to keep rows apart is watched by its training loss.
            Fit(x, y, covariates, series, passes, startsOver);
            return;
        }

        var firstX = CovariateCount > 0 ? x.GetSubMatrix(0, 0, learned, x.Columns) : x;
        var firstY = y.GetSubVector(0, learned);
        AiDotNet.Training.TrainedStateCopy<T>? chosen = null;
        byte[]? chosenOptimizer = null;
        bool completed = false;
        try
        {
            Fit(firstX, firstY, x, y, null, startsOver: true);
            if (!StoppedFromOutside && _bestPass is int best)
            {
                chosen = new AiDotNet.Training.TrainedStateCopy<T>(Network);
                chosen.Capture();
                chosenOptimizer = AiDotNet.Training.OptimizerStateCopy.Capture(TrainingOptimizer);
                Fit(x, y, null, null, best, startsOver: false);
                // A cancellation between two epochs only ends the loop; the base notes it after this method.
                completed = !StoppedFromOutside && !TrainingCancellationToken.IsCancellationRequested;
            }
        }
        finally
        {
            _untrained = null;
            if (!completed)
            {
                // Stopped: the first fit is finished and the second is not. Its forecasts still go on from the whole series.
                if (chosen is not null)
                {
                    Prepare(firstX, firstY);
                    chosen.Restore();
                    AiDotNet.Training.OptimizerStateCopy.Restore(TrainingOptimizer, chosenOptimizer);
                }

                _series = y.Clone();
                if (CovariateCount > 0) _covariates = Standardized(x);
            }
        }
    }

    // Trains on every window of the series. `following`, when given, is the series and what comes after it: the pass with
    // the lowest loss there is kept. `passes` trains for exactly that many, from where the last such fit started.
    // `startsOver` keeps the untrained network for that.
    private void Fit(
        Matrix<T> x, Vector<T> y, Matrix<T>? followingCovariates, Vector<T>? following, int? passes, bool startsOver)
    {
        int lookback = Lookback, horizon = Horizon, samples = y.Length - lookback - horizon + 1;
        var windows = Prepare(x, y);
        var laterLoss = LaterLoss(followingCovariates, following, y.Length);
        IOwnTrainingSetup<T> network = Network;
        if (passes is null)
        {
            _untrained = null;
            _bestPass = null;
            if (startsOver)
            {
                _untrained = new AiDotNet.Training.TrainedStateCopy<T>(Network);
                _untrained.Capture();
            }
        }
        else if (_untrained is not null)
        {
            _untrained.Restore();
            _untrained = null;
            (network.ResolveTrainingOptimizer() as OptimizerBase<T, Tensor<T>, Tensor<T>>)?.Reset();
        }

        if (ReportsDefaultLength && passes is null && DefaultLengthNotice is { } notice)
            System.Diagnostics.Trace.TraceWarning("[AiDotNet] " + notice);
        var optimizer = network.ResolveTrainingOptimizer().GetOptions();
        var recipe = PaperOptimizerFactory.Find(Network);
        int epochs = passes ?? optimizer.ConfiguredMaxIterations ?? (recipe is { Epochs: > 0 } ? recipe.Epochs : optimizer.MaxIterations);
        int batchSize = Math.Min(samples, (optimizer as AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>)?.BatchSize ?? 32);
        long stepsLeft = passes is null && optimizer.ConfiguredMaxIterations is null && recipe is { Epochs: <= 0, TrainingSteps: > 0 }
            ? recipe.TrainingSteps
            : long.MaxValue;
        long stepsPerEpoch = samples / batchSize;
        if (stepsLeft != long.MaxValue) epochs = int.MaxValue;
        var length = Training.TrainingRunLength.Of(stepsPerEpoch, epochs, stepsLeft);
        network.BeginTrainingRun(length.Updates, length.Epochs);

        // The pass with the lowest loss is left, not the ones waited through after it.
        bool keepsBest = passes is null && (laterLoss is not null || Options.UseEarlyStopping);
        var best = keepsBest ? new AiDotNet.Training.TrainedStateCopy<T>(Network) : null;
        double bestLoss = double.PositiveInfinity;
        int lastPass = 0, bestPass = 0;
        bool trainedSinceBest = false;
        _stopsWithoutImprovement = passes is null;
        var random = RandomHelper.CreateSeededRandom(SeedOr(1));
        var order = Enumerable.Range(0, samples).ToArray();
        try
        {
            using var viewScope = Network.EnterTimeSeriesViewScope(Options.MaxPredictionAbsValue);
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
                    int[] firstTimes = new ArraySegment<int>(order, start, batchSize).ToArray();
                    trainedSinceBest = true;
                    Network.Train(
                        Input(history, lookback, horizon, Trained, (b, t) => firstTimes[b] + t), Engine.Reshape(target, new[] { batchSize, horizon, 1 }));
                    lossSum += NumOps.ToDouble(network.GetLastLoss());
                    batches++;
                }

                T loss = NumOps.FromDouble(lossSum / batches);
                network.EndTrainingEpoch(loss);
                lastPass = epoch + 1;
                double watched = laterLoss is null ? lossSum / batches : laterLoss();
                if (best is not null && watched < bestLoss)
                {
                    bestLoss = watched;
                    bestPass = lastPass;
                    best.Capture();
                    trainedSinceBest = false;
                }

                if (!ReportEpoch(epoch, epochs == int.MaxValue ? 0 : epochs, NumOps.FromDouble(watched))) break;
            }
        }
        finally
        {
            if (best is not null && bestPass > 0 && trainedSinceBest) best.Restore();
            // Without a finite loss to compare, the passes that were made.
            if (startsOver && lastPass > 0) _bestPass = bestPass > 0 ? bestPass : lastPass;
            Network.SetTrainingMode(false);
        }
    }

    // Takes over the training series, and gives its windows [samples, input length + horizon] as the network reads them.
    private Tensor<T> Prepare(Matrix<T> x, Vector<T> y)
    {
        _series = y.Clone();
        _trainedLength = y.Length;
        FitCovariates(x);
        (_mean, _deviation) = (0.0, 1.0);
        double[] values = ArimaEstimation.ToDoubles(y);
        if (Network.ReadsRawValues) KeepSeriesAsIs();
        else values = RemoveFittedTrend(values);

        if (!Network.ReadsRawValues && !Network.ScalesWindows)
        {
            if (LearnsChanges)
            {
                // The usual size of a change. Its mean stays in: a change of nothing has to stay nothing.
                var (mean, deviation) = TimeSeriesEngineOps<double>.PopulationMeanStd(Changes(values, 0).ToVector());
                _deviation = Math.Sqrt(mean * mean + deviation * deviation);
            }
            else
            {
                (_mean, _deviation) = TimeSeriesEngineOps<double>.PopulationMeanStd(new Vector<double>(values));
            }

            if (!(_deviation >= 1e-12)) _deviation = 1.0;
        }

        return Windows(values, 0);
    }

    // Every window from `first` on as the network reads it. Rounded to T only once the level is out and the values are scaled.
    private Tensor<T> Windows(double[] values, int first)
        => LearnsChanges
            ? Engine.TensorDivideScalar(Changes(values, first), _deviation).Cast<T>()
            : Engine.TensorUnfold(
                Tensor<T>.FromVector(TimeSeriesEngineOps<T>.StandardizeInDouble(values.AsSpan(first).ToArray(), _mean, _deviation)),
                0, Lookback + Horizon, 1);

    // Every window from `first` on, less the last value of its history.
    private Tensor<double> Changes(double[] values, int first)
    {
        int lookback = Lookback, length = lookback + Horizon;
        var windows = Engine.TensorUnfold(Tensor<double>.FromVector(new Vector<double>(values.AsSpan(first).ToArray())), 0, length, 1);
        int count = windows.Shape[0];
        double[] last = LastObserved(values).AsSpan(first + lookback - 1, count).ToArray();
        return Engine.TensorSubtract(windows, Engine.TensorTile(
            Engine.Reshape(Tensor<double>.FromVector(new Vector<double>(last)), new[] { count, 1 }), new[] { 1, length }));
    }

    // The last value known at each time; a missing one is passed over.
    private static double[] LastObserved(double[] values)
    {
        var observed = (double[])values.Clone();
        for (int t = 0; t < observed.Length; t++)
            if (double.IsNaN(observed[t])) observed[t] = t == 0 ? 0.0 : observed[t - 1];
        return observed;
    }

    // The network's loss on the windows whose targets come after the first `learned` values, or null without such windows.
    private Func<double>? LaterLoss(Matrix<T>? covariates, Vector<T>? series, int learned)
    {
        int lookback = Lookback, horizon = Horizon, first = learned - lookback;
        int count = series is null ? 0 : series.Length - learned - horizon + 1;
        if (series is null || count < 1) return null;

        double[] values = ArimaEstimation.ToDoubles(series);
        for (int t = 0; t < values.Length; t++) values[t] -= TrendOffsetAt(t);
        var windows = Windows(values, first);
        var known = CovariateCount > 0 && covariates is not null ? new KnownCovariates(Standardized(covariates), 0) : Trained;
        var input = Input(
            Engine.TensorSlice(windows, new[] { 0, 0 }, new[] { count, lookback }), lookback, horizon, known, (b, t) => first + b + t);
        var target = Engine.TensorSlice(windows, new[] { 0, lookback }, new[] { count, horizon });

        // Copies: the memory of training's own tensors is used again by later steps.
        var inputs = new Tensor<T>(input.ToArray(), input.Shape.ToArray());
        var targets = new Tensor<T>(target.ToArray(), new[] { count, horizon, 1 });
        return () => NumOps.ToDouble(Network.EvaluateHeldOutLoss(inputs, targets, Network.DefaultLossFunction, WindowsPerBatch));
    }

    private void FitCovariates(Matrix<T> x)
    {
        int count = CovariateCount;
        _covariateMeans = new double[count];
        _covariateDeviations = new double[count];
        _covariates = new Matrix<T>(0, 0);
        if (count == 0) return;
        for (int c = 0; c < count; c++)
        {
            (_covariateMeans[c], _covariateDeviations[c]) = TimeSeriesEngineOps<T>.PopulationMeanStd(x.GetColumn(c));
            if (_covariateDeviations[c] < 1e-12) _covariateDeviations[c] = 1.0;
        }

        _covariates = Standardized(x);
    }

    private Matrix<T> Standardized(Matrix<T> covariates)
    {
        // In double, like the series: a mean rounded to T would shift every value.
        var values = Tensor<T>.FromMatrix(covariates).Cast<double>();
        int count = covariates.Columns;
        var means = Tensor<double>.FromVector(new Vector<double>(_covariateMeans));
        var deviations = Tensor<double>.FromVector(new Vector<double>(_covariateDeviations));
        return Engine.TensorDivide(
            Engine.TensorSubtract(values, Engine.TensorTile(Engine.Reshape(means, new[] { 1, count }), new[] { covariates.Rows, 1 })),
            Engine.TensorTile(Engine.Reshape(deviations, new[] { 1, count }), new[] { covariates.Rows, 1 })).Cast<T>().ToMatrix();
    }

    private KnownCovariates Trained => new(_covariates, 0);

    // The covariates of a history that ends just before `end` and of the steps after it.
    private KnownCovariates Known(Vector<T> history, int end, int steps, Matrix<T>? given)
    {
        int count = CovariateCount;
        if (count == 0)
            return given is null
                ? Trained
                : throw new ArgumentException($"{Network.GetType().Name} was set up without covariates, so it cannot use any.", nameof(given));
        if (given is null)
            throw new ArgumentException(
                $"{Network.GetType().Name} was trained with {count} covariates: pass their values as exogenousVariables, one row for " +
                $"each of the {steps} steps to forecast.", "exogenousVariables");
        if (given.Columns != count || given.Rows != steps && given.Rows != history.Length + steps)
            throw new ArgumentException(
                $"exogenousVariables must have {count} columns and {steps} rows, one per step to forecast (or {history.Length + steps}, " +
                $"those of the history first); it is [{given.Rows}, {given.Columns}].", "exogenousVariables");
        var rows = Standardized(given);
        if (given.Rows != steps) return new(rows, end - history.Length);

        // Only the training series has covariates of its own here.
        int compared = Math.Min(Math.Min(history.Length, Lookback), _series.Length);
        double[] recent = ArimaEstimation.ToDoubles(history.GetSubVector(history.Length - compared, compared));
        double[] trained = ArimaEstimation.ToDoubles(_series.GetSubVector(_series.Length - compared, compared));
        for (int i = 0; i < compared; i++)
            if (end != _series.Length || Math.Abs(recent[i] - trained[i]) > 1e-6 * Math.Max(1.0, Math.Abs(trained[i])))
                throw new ArgumentException(
                    "This history is not the training series, so exogenousVariables needs a row for each of its " +
                    $"{history.Length} values too, before the {steps} rows of the steps to forecast.", "exogenousVariables");
        return new(
            Engine.TensorConcatenate(new[] { Tensor<T>.FromMatrix(_covariates), Tensor<T>.FromMatrix(rows) }, 0).ToMatrix(), 0);
    }

    // The network's input for windows [batch, lookback]: with an age or covariates, those of every step beside the series,
    // which is zero over the steps to forecast. `time` gives the time of step t of window b. Past the last known row its
    // values repeat, which only happens for steps nobody asked for.
    private Tensor<T> Input(Tensor<T> windows, int lookback, int steps, KnownCovariates known, Func<int, int, int> time)
    {
        int batch = windows.Shape[0], length = lookback + steps, count = CovariateCount;
        if (!ReadsColumns) return Engine.Reshape(windows, new[] { batch, lookback, 1 });
        var times = new int[batch * length];
        for (int i = 0; i < times.Length; i++) times[i] = time(i / length, i % length);

        var columns = new List<Tensor<T>>
        {
            Engine.Reshape(Engine.TensorConcatenate(new[] { windows, new Tensor<T>(new[] { batch, steps }) }, 1), new[] { batch, length, 1 }),
        };
        if (Network.ReadsAge)
        {
            // §3.4: standardized over the training observations.
            double n = Math.Max(_trainedLength, 2), deviation = Math.Sqrt((n * n - 1) / 12.0);
            double[] ages = Array.ConvertAll(times, t => (t - (n - 1) / 2.0) / deviation);
            columns.Add(Engine.Reshape(Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(ages)), new[] { batch, length, 1 }));
        }

        if (count > 0)
        {
            int[] rows = Array.ConvertAll(times, t => Math.Min(Math.Max(t - known.First, 0), known.Rows.Rows - 1));
            columns.Add(Engine.Reshape(
                Engine.TensorIndexSelect(Tensor<T>.FromMatrix(known.Rows), new Tensor<int>(new[] { rows.Length }, new Vector<int>(rows)), 0),
                new[] { batch, length, count }));
        }

        return Engine.TensorConcatenate(columns.ToArray(), 2);
    }

    /// <summary>
    /// The forecasts after several histories, <c>[histories, horizon, outputs]</c> in the units of the series. History b is
    /// <c>values[firsts[b] .. ends[b])</c>; one shorter than the input length is filled on the left with its first value,
    /// or with NaN for a network that reads missing values.
    /// <c>times[b]</c> is the time of its first forecast step, counted from the start of training.
    /// </summary>
    private double[][][] ForecastAfter(
        Vector<T> values, int[] firsts, int[] ends, int[] times, double[]? levels, KnownCovariates known,
        int? steps = null, ForecastSamplingOptions? sampling = null)
    {
        bool samples = Network.SamplesFutures;
        int lookback = Lookback, horizon = samples && steps is int wanted ? wanted : Horizon;
        bool marksMissing = Network.ReadsMissingValues;
        // Only the values the windows read: a long history is asked for its last window again and again.
        int from = Enumerable.Range(0, ends.Length).Select(i => Math.Max(firsts[i], ends[i] - lookback)).DefaultIfEmpty(0).Min();
        int until = ends.DefaultIfEmpty(0).Max();
        double[] source = until > from ? ArimaEstimation.ToDoubles(values.GetSubVector(from, until - from)) : Array.Empty<double>();
        double[] numbersGiven = LearnsChanges ? ArimaEstimation.ToDoubles(values) : Array.Empty<double>();
        var result = new double[ends.Length][][];
        for (int start = 0; start < ends.Length; start += WindowsPerBatch)
        {
            int count = Math.Min(WindowsPerBatch, ends.Length - start);
            var observed = new double[count * lookback];
            var lastValues = new double[count];
            for (int b = 0; b < count; b++)
            {
                int first = firsts[start + b], end = ends[start + b];
                if (end <= first) throw new ArgumentException("A forecast needs at least one observed value.");
                if (LearnsChanges)
                {
                    int last = end - 1;
                    while (last > first && double.IsNaN(numbersGiven[last])) last--;
                    lastValues[b] = double.IsNaN(numbersGiven[last])
                        ? 0.0
                        : numbersGiven[last] - TrendOffsetAt(times[start + b] - (end - last));
                }

                for (int t = 0; t < lookback; t++)
                {
                    int index = Math.Max(first, end - lookback + t);
                    observed[b * lookback + t] = marksMissing && end - lookback + t < first
                        ? double.NaN
                        : source[index - from] - TrendOffsetAt(times[start + b] - (end - index)) - lastValues[b];
                }
            }

            var window = Tensor<T>.FromVector(
                TimeSeriesEngineOps<T>.StandardizeInDouble(observed, _mean, _deviation), new[] { count, lookback });
            int offset = start;
            var input = Input(window, lookback, horizon, known, (b, t) =>
            {
                int end = ends[offset + b];
                int position = t < lookback ? Math.Max(firsts[offset + b], end - lookback + t) : end + t - lookback;
                return times[offset + b] - end + position;
            });
            Tensor<T> forecast;
            using (Network.EnterTimeSeriesViewScope(Options.MaxPredictionAbsValue))
            {
                forecast = samples
                    ? Network.SampleQuantiles(input, horizon, levels ?? new[] { 0.5 }, levels is null ? null : sampling)
                    : Network.Forecast(input, levels);
            }
            int outputs = forecast.Length / (count * horizon);
            if (outputs == 0 || forecast.Length != count * horizon * outputs || levels is not null && outputs != levels.Length)
                throw new InvalidOperationException(
                    $"{Network.GetType().Name} forecast {forecast.Length} values for {count} windows of {horizon} steps.");
            double[] numbers = TimeSeriesEngineOps<T>.DestandardizeInDouble(forecast.Contiguous().ToVector(), _deviation, _mean);
            for (int b = 0; b < count; b++)
            {
                var forecasts = new double[horizon][];
                for (int h = 0; h < horizon; h++)
                {
                    double trend = TrendOffsetAt(times[start + b] + h) + lastValues[b];
                    forecasts[h] = new double[outputs];
                    for (int o = 0; o < outputs; o++) forecasts[h][o] = numbers[(b * horizon + h) * outputs + o] + trend;
                }

                result[start + b] = forecasts;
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
        // TrainCore stores the history before its first batch. Only a completed fit (including
        // cancellation accepted by the base) makes those weights usable. A pristine pretrained
        // network may still consume a raw history without ever fitting.
        if (!IsTrained && (_series.Length != 0 || !Network.ForecastsWithoutTraining))
            throw new InvalidOperationException("The model must be trained before forecasting.");
    }

    private Vector<T> Guarded(double[] values) => GuardPredictions(Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(values)));

    /// <inheritdoc/>
    public override Vector<T> Forecast(Vector<T> history, int steps) => Forecast(history, steps, null);

    /// <inheritdoc/>
    public Vector<T> Forecast(Vector<T> history, int steps, Matrix<T>? exogenousVariables)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        if (history.Length == 0) throw new ArgumentException("The history must hold at least one value.", nameof(history));
        if (steps < 1) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        RequireTrained();
        return Guarded(Continue(history, steps, Known(history, EndOf(history.Length), steps, exogenousVariables)));
    }

    /// <summary>The steps after the training series, one for each row of their covariates.</summary>
    internal Vector<T> ForecastWithCovariates(Matrix<T> covariates) => Forecast(_series, covariates.Rows, covariates);

    private double[] Continue(Vector<T> history, int steps, KnownCovariates known)
    {
        int end = EndOf(history.Length);
        if (Network.SamplesFutures)
            return Array.ConvertAll(
                ForecastAfter(history, new[] { 0 }, new[] { history.Length }, new[] { end }, null, known, steps)[0], Point);
        var forecast = new List<double>();
        var extended = history;
        while (forecast.Count < steps)
        {
            double[] next = Array.ConvertAll(
                ForecastAfter(extended, new[] { 0 }, new[] { extended.Length }, new[] { end + forecast.Count }, null, known)[0], Point);
            forecast.AddRange(next);
            extended = Vector<T>.Concatenate(extended, Rounded(next));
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
        var (levels, requested) = Requested(quantiles);
        return ToMatrix(ForecastRows(input, levels, ForecastSampling), requested);
    }

    /// <inheritdoc/>
    public Matrix<T> ForecastQuantiles(
        Vector<T> history, int steps, double[]? quantiles = null, ForecastSamplingOptions? sampling = null,
        Matrix<T>? exogenousVariables = null)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        if (history.Length == 0) throw new ArgumentException("The history must hold at least one value.", nameof(history));
        if (steps < 1) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        var (levels, requested) = Requested(quantiles);
        RequireTrained();
        var known = Known(history, EndOf(history.Length), steps, exogenousVariables);
        return ToMatrix(ContinueQuantiles(history, steps, levels, sampling ?? ForecastSampling, known), requested);
    }

    // Each step's quantiles at every level of the model, after a history that starts where training started.
    private double[][] ContinueQuantiles(
        Vector<T> history, int steps, double[] levels, ForecastSamplingOptions sampling, KnownCovariates known)
    {
        int end = EndOf(history.Length);
        if (Network.SamplesFutures)
            return ForecastAfter(history, new[] { 0 }, new[] { history.Length }, new[] { end }, levels, known, steps, sampling)[0];
        int kept = Math.Min(history.Length, Lookback);
        double[] recent = ArimaEstimation.ToDoubles(history.GetSubVector(history.Length - kept, kept));
        double[][] own = ForecastAfter(history, new[] { 0 }, new[] { history.Length }, new[] { end }, levels, known)[0];
        return ForecastPathSampler.Forecast(own, levels, Enumerable.Range(0, levels.Length).ToArray(), steps, sampling, drawn =>
        {
            // ForecastAfter reads only the final lookback for each path. Keep the full
            // time offset below so trend and future covariates still use the actual step.
            int generated = Math.Min(Lookback, drawn[0].Length);
            int observed = Math.Min(recent.Length, Lookback - generated);
            int length = observed + generated;
            var values = new double[checked(drawn.Length * length)];
            for (int path = 0; path < drawn.Length; path++)
            {
                int offset = path * length;
                Array.Copy(recent, recent.Length - observed, values, offset, observed);
                drawn[path].Span.Slice(drawn[path].Length - generated)
                    .CopyTo(values.AsSpan(offset + observed, generated));
            }
            var firsts = Enumerable.Range(0, drawn.Length).Select(i => i * length).ToArray();
            var forecasts = ForecastAfter(
                ArimaEstimation.ToVector<T>(values), firsts, Array.ConvertAll(firsts, first => first + length),
                Enumerable.Repeat(end + drawn[0].Length, drawn.Length).ToArray(), levels, known);
            return Array.ConvertAll(forecasts, horizon => horizon[0]);
        });
    }

    // Each row's forecast: the network's outputs without levels, one value per level with them.
    private double[][] ForecastRows(Matrix<T> input, double[]? levels, ForecastSamplingOptions? sampling)
    {
        RequireTrained();
        int rows = input.Rows, trained = _series.Length;
        if (rows == 0) return Array.Empty<double[]>();
        var known = Trained;
        bool covariates = CovariateCount > 0;
        if (covariates)
        {
            // The rows are covariates: those of the training observations, or of the steps after them.
            if (input.Columns != CovariateCount)
                throw new ArgumentException(
                    $"{Network.GetType().Name} reads {CovariateCount} covariates, so each row must hold those; it has {input.Columns} columns.",
                    nameof(input));
            if (trained == 0) throw new InvalidOperationException("The model must be trained before predicting from covariates.");
            known = rows == trained ? new(Standardized(input), 0) : Known(_series, trained, rows, input);
        }

        if (!covariates && trained == 0 && input.Columns == 1)
            throw new InvalidOperationException(
                "One column asks about times of the training series, and the model was not trained. Use Forecast(history, steps).");
        if (!covariates && input.Columns != 1 && rows != trained)
        {
            int columns = input.Columns;
            var starts = Enumerable.Range(0, rows).Select(i => i * columns).ToArray();
            var forecasts = ForecastAfter(
                input.ToRowVector(), starts, Array.ConvertAll(starts, start => start + columns),
                Enumerable.Repeat(EndOf(columns), rows).ToArray(), levels, known, 1, sampling);
            return Array.ConvertAll(forecasts, horizon => horizon[0]);
        }

        int[] positions = covariates
            ? Enumerable.Range(rows == trained ? 0 : trained, rows).ToArray()
            : input.Columns == 1 ? ForecastPositions(input, trained) : Enumerable.Range(0, rows).ToArray();
        int[] inside = positions.Where(position => position > 0 && position < trained).Distinct().ToArray();
        var oneStep = new Dictionary<int, double[]>();
        if (inside.Length > 0)
        {
            var forecasts = ForecastAfter(_series, new int[inside.Length], inside, inside, levels, known, 1, sampling);
            for (int i = 0; i < inside.Length; i++) oneStep[inside[i]] = forecasts[i][0];
        }

        int beyond = positions.Max() - trained + 1;
        double[][] ahead = beyond <= 0
            ? Array.Empty<double[]>()
            : levels is null || sampling is null
                ? Array.ConvertAll(Continue(_series, beyond, known), value => new[] { value })
                : ContinueQuantiles(_series, beyond, levels, sampling, known);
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

    // The levels to forecast, and the positions of the requested ones among them.
    private (double[] Levels, int[] Columns) Requested(double[]? quantiles)
    {
        var levels = QuantileLevels;
        if (levels.Count == 0)
            throw new NotSupportedException(
                $"{Network.GetType().Name} is set up for point forecasts, so it has no quantiles to give. " +
                "Use a model trained on quantile levels.");
        if (Network.SamplesFutures)
        {
            double[] any = quantiles ?? levels.ToArray();
            foreach (double level in any)
                if (!(level > 0 && level < 1))
                    throw new ArgumentOutOfRangeException(nameof(quantiles), level, "A quantile level lies between 0 and 1.");
            return (any, Enumerable.Range(0, any.Length).ToArray());
        }

        if (quantiles is null) return (levels.ToArray(), Enumerable.Range(0, levels.Count).ToArray());
        return (levels.ToArray(), Array.ConvertAll(quantiles, wanted =>
        {
            for (int i = 0; i < levels.Count; i++)
                if (Math.Abs(levels[i] - wanted) < 1e-9) return i;
            throw new NotSupportedException(
                $"{Network.GetType().Name} was trained on the quantile levels {string.Join(", ", levels)}, not {wanted}.");
        }));
    }

    private Matrix<T> ToMatrix(double[][] rows, int[] columns)
    {
        if (rows.Length == 0 || columns.Length == 0) return new Matrix<T>(rows.Length, columns.Length);
        Vector<T> guarded = Guarded(rows.SelectMany(row => columns.Select(column => row[column])).ToArray());
        return new Tensor<T>(new[] { rows.Length, columns.Length }, guarded).ToMatrix();
    }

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
        // The target shares the trend's number: files from before it have zero there, which is Value.
        writer.Write((int)Options.Trend | (int)Options.Target << 8);
        writer.Write(_series.Length);
        foreach (double value in ArimaEstimation.ToDoubles(_series)) writer.Write(value);
        writer.Write(_mean);
        writer.Write(_deviation);
        writer.Write(_trainedLength);
        writer.Write(_covariates.Rows);
        writer.Write(_covariates.Columns);
        foreach (double value in ArimaEstimation.ToDoubles(_covariates.ToRowVector())) writer.Write(value);
        foreach (double value in _covariateMeans.Concat(_covariateDeviations)) writer.Write(value);
        writer.Write(_sampling.Samples ?? 0);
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
        _network ??= ModelTypeRegistry.CreateRegistered<T, ForecastingModelBase<T>>(name);

        using (SerializedArchitectureAdoption.Begin()) LoadNetwork(network);
        int settings = reader.ReadInt32();
        Options.Trend = (AiDotNet.Enums.AutoRegressiveTrend)(settings & 0xFF);
        Options.Target = (AiDotNet.Enums.ForecastTarget)(settings >> 8);
        var series = new double[reader.ReadInt32()];
        for (int i = 0; i < series.Length; i++) series[i] = reader.ReadDouble();
        _series = ArimaEstimation.ToVector<T>(series);
        _mean = reader.ReadDouble();
        _deviation = reader.ReadDouble();

        _trainedLength = reader.ReadInt32();
        int observations = reader.ReadInt32(), covariates = reader.ReadInt32();
        double[] Read(int count)
        {
            var values = new double[count];
            for (int i = 0; i < count; i++) values[i] = reader.ReadDouble();
            return values;
        }

        _covariates = observations == 0
            ? new Matrix<T>(0, 0)
            : Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(Read(observations * covariates)), new[] { observations, covariates }).ToMatrix();
        _covariateMeans = Read(covariates);
        _covariateDeviations = Read(covariates);

        int samples = reader.ReadInt32();
        var sampling = new ForecastSamplingOptions { Samples = samples > 0 ? samples : null };
        bool seeded = reader.ReadBoolean();
        int seed = reader.ReadInt32();
        if (seeded) sampling.Seed = seed;
        int interpolation = reader.ReadInt32();
        if (interpolation >= 0) sampling.Interpolation = (AiDotNet.Enums.ForecastQuantileInterpolation)interpolation;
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
