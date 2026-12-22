using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.TimeSeries;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Chronos-T5 (Ansari et al. 2024) with the finance models' tensor API: probabilistic forecasting by a T5 language
/// model over mean-scaled, uniformly binned time series tokens.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// This model and <see cref="ChronosFoundationModel{T}"/> share one network, which matches the official
/// chronos-forecasting code and Hugging Face's T5 to 1e-12: the MeanScaleUniformBins tokenizer, the T5 v1.0
/// encoder-decoder, the token cross-entropy, and forecasts as the median of sampled paths (temperature, top-k, top-p).
/// The released checkpoints load with <see cref="LoadPretrainedWeights"/> into a model built from
/// <see cref="ChronosOptions{T}.FromPretrainedConfig"/>.
/// </para>
/// <para>
/// <see cref="Forecast"/> reads a context <c>[L]</c> (or a batch <c>[B, L]</c>) and returns the PredictionLength-step
/// median forecast; with quantiles it returns them instead, quantile-major. Training takes a context and the
/// PredictionLength values after it (or a batch of each) and takes one step of the paper's recipe (AdamW with weight
/// decay 0.01, the learning rate annealed linearly to zero over TrainingSteps) on the cross-entropy of their tokens.
/// </para>
/// <para><b>For Beginners:</b> Chronos turns numbers into "words" (bins) and uses a language model to predict the next
/// words. Sampling many possible continuations and taking their median gives the forecast; their spread gives its
/// uncertainty.</para>
/// </remarks>
/// <example>
/// <code>
/// var context = Tensor&lt;double&gt;.CreateRandom(2, 4);
/// var options = new ChronosFinanceOptions&lt;double&gt;(ChronosOptions&lt;double&gt;.FromPretrainedConfig("chronos-t5-small/config.json"));
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression, inputSize: options.T5.ContextLength, outputSize: options.T5.PredictionLength);
/// var model = new Chronos&lt;double&gt;(architecture, options);
/// model.LoadPretrainedWeights("chronos-t5-small/model.safetensors");
/// Tensor&lt;double&gt; forecast = model.Forecast(context);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Chronos: Learning the Language of Time Series", "https://arxiv.org/abs/2403.07815", Year = 2024, Authors = "Abdul Fatir Ansari, Lorenzo Stella, Caner Turkmen, Xiyuan Zhang, Pedro Mercado, Huibin Shen, Oleksandr Shchur, Syama Sundar Rangapuram, Sebastian Pineda Arango, Shubham Kapoor, Jasper Zschiegner, Danielle C. Maddix, Hao Wang, Michael W. Mahoney, Kari Torkkola, Andrew Gordon Wilson, Michael Bohlke-Schneider, Yuyang Wang")]
[AiDotNet.Attributes.PreprocessesInput("Chronos's tokenizer mean-scales and quantizes the context into a sequence of token ids before the tied embedding, so Layers[0] never sees the real-valued series.")]
[AiDotNet.Attributes.StackInputLayout(AiDotNet.Enums.TensorAxis.Time)]
public partial class Chronos<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly ChronosFinanceOptions<T>? _options;
    private ChronosT5<T>? _core;
    private Random? _trainingRandom;

    private Random TrainingRandom => _trainingRandom ?? throw new InvalidOperationException("The Chronos network is not built.");
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    /// <summary>
    /// Creates a Chronos-T5, randomly initialized as the official training does.
    /// </summary>
    /// <param name="architecture">The architecture; its input and output sizes are the context and prediction
    /// lengths. Custom layers are not supported.</param>
    /// <param name="options">The sizes, decoding and training settings; the defaults are Chronos-T5 (Small) and the
    /// paper's recipe.</param>
    /// <param name="optimizer">An optimizer to train with instead of the paper's AdamW.</param>
    public Chronos(
        NeuralNetworkArchitecture<T> architecture,
        ChronosFinanceOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        // The model holds its own copy, so later edits to the caller's options reach neither it nor its clones.
        _options = new ChronosFinanceOptions<T>(options ?? new ChronosFinanceOptions<T>());
        _options.Validate();
        Options = _options;
        InitializeLayers();
        _optimizer = optimizer ?? Core.CreateOptimizer();
        SetBaseTrainOptimizer(_optimizer);
    }

    private ChronosT5<T> Core => _core ?? throw new InvalidOperationException("The Chronos network is not built.");

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _core is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("Chronos builds Chronos-T5 from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _core = new ChronosT5<T>(Engine, layers, _options.T5, _options.DropoutRate);
        _core.InitializeLikeReference(RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _trainingRandom = RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1000);
        Layers.AddRange(layers);
    }

    /// <summary>
    /// Trains on one long series with the paper's recipe (section 5.2 and the official training script): each of
    /// <see cref="ChronosT5Settings.TrainingSteps"/> steps draws <see cref="ChronosT5Settings.BatchSize"/>
    /// windows split at random points at least <see cref="ChronosT5Settings.MinPast"/> values in, drops observed
    /// values with a probability drawn up to <see cref="ChronosT5Settings.MissingValueProbability"/>, and takes
    /// one AdamW step on the windows' token cross-entropy.
    /// </summary>
    /// <param name="series">The series, at least MinPast + PredictionLength values long.</param>
    public void TrainOnSeries(Tensor<T> series)
    {
        if (series is null) throw new ArgumentNullException(nameof(series));
        var values = new double[series.Length];
        var span = series.Data.Span;
        for (int i = 0; i < values.Length; i++) values[i] = NumOps.ToDouble(span[i]);
        var random = TrainingRandom;
        SetTrainingMode(true);
        try
        {
            Core.Train(values, random, System.Threading.CancellationToken.None, stopAtCancellation: false,
                prepare: RemovesTrend ? WithoutTrend : null);
        }
        finally
        {
            SetTrainingMode(false);
        }
    }

    /// <summary>Loads a released Chronos-T5 checkpoint's <c>model.safetensors</c>; build the model with
    /// <see cref="ChronosOptions{T}.FromPretrainedConfig"/> of the same checkpoint.</summary>
    public void LoadPretrainedWeights(string path) => Core.LoadPretrainedWeights(path);

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => Core.Settings.ContextLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => Core.Settings.PredictionLength;

    /// <inheritdoc/>
    public override int NumFeatures => 1;

    /// <inheritdoc/>
    public override int PatchSize => 1;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => true;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The vocabulary: the bins plus PAD and EOS.</summary>
    public int NumTokens => Core.Settings.NumTokens;

    /// <summary>The released size whose d_model is nearest this model's (Tiny 256, Mini 384, Small 512, Base 768,
    /// Large 1024).</summary>
    public FoundationModelSize ModelSize
    {
        get
        {
            var sizes = new[] { (256, FoundationModelSize.Tiny), (384, FoundationModelSize.Mini), (512, FoundationModelSize.Small),
                (768, FoundationModelSize.Base), (1024, FoundationModelSize.Large) };
            return sizes.OrderBy(s => Math.Abs(s.Item1 - Core.Settings.ModelDim)).First().Item2;
        }
    }

    /// <summary>The context the model reads; a longer history is truncated to its last ContextLength values.</summary>
    public override int MaxContextLength => Core.Settings.ContextLength;

    /// <summary>The steps one sampling pass predicts; <see cref="AutoregressiveForecast"/> continues past it.</summary>
    public override int MaxPredictionHorizon => Core.Settings.PredictionLength;

    #endregion

    #region Forecasting

    // Each forecast draws from a sampler seeded by Options.Seed, so the same call returns the same forecast.
    private Random Sampler() => RandomHelper.CreateSeededRandom((_options!.Seed ?? 42) + 7);

    private bool RemovesTrend => (_options?.Trend ?? AutoRegressiveTrend.None) != AutoRegressiveTrend.None;

    // The slope per step of the trend Options.Trend finds in the values of a context the model reads.
    private double Slope(double[] context)
    {
        if (!RemovesTrend || _options is null) return 0.0;
        int start = Math.Max(0, context.Length - Core.Settings.ContextLength);
        var read = Interpolated(context.Skip(start).ToArray());
        if (read.Length < 3) return 0.0;
        int period = _options.Trend == AutoRegressiveTrend.Auto ? ArimaEstimation.DetectSeasonalPeriod(read) : 0;
        return ArimaEstimation.ChooseBaseline(read, _options.Trend, period, arOrder: 1).Slope;
    }

    // The values with each missing one (NaN) on the line between its observed neighbours; empty when all are missing.
    private static double[] Interpolated(double[] values)
    {
        int[] seen = Enumerable.Range(0, values.Length).Where(i => !double.IsNaN(values[i])).ToArray();
        if (seen.Length == 0) return Array.Empty<double>();
        if (seen.Length == values.Length) return values;
        var filled = new double[values.Length];
        for (int i = 0, next = 0; i < values.Length; i++)
        {
            while (next < seen.Length && seen[next] < i) next++;
            int after = seen[Math.Min(next, seen.Length - 1)], before = seen[Math.Max(0, next < seen.Length && seen[next] == i ? next : next - 1)];
            double share = after == before ? 0.0 : (double)(i - before) / (after - before);
            filled[i] = values[before] + share * (values[after] - values[before]);
        }
        return filled;
    }

    // The values less slope * time, where the first value's time is given and a context's last value has time 0.
    private static double[] WithoutTrend(double[] values, double slope, int firstTime)
        => slope == 0.0 ? values : values.Select((value, i) => value - slope * (firstTime + i)).ToArray();

    // A training window without the trend of its context; the future's values play no part in the fit.
    private (double[] Context, double[] Future) WithoutTrend(double[] context, double[] future)
    {
        double slope = Slope(context);
        return (WithoutTrend(context, slope, 1 - context.Length), WithoutTrend(future, slope, 1));
    }

    // The sampled paths after a context: sampled without its trend, which is then put back.
    private double[][] SamplePaths(double[] context, int steps)
    {
        double slope = Slope(context);
        var paths = Core.SamplePaths(WithoutTrend(context, slope, 1 - context.Length), steps, Sampler());
        return slope == 0.0 ? paths : paths.Select(path => WithoutTrend(path, -slope, 1)).ToArray();
    }

    private double[][] SamplePaths(Vector<T> history, int steps)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        if (history.Length == 0) throw new ArgumentException("Chronos needs at least one observed value to forecast from.", nameof(history));
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "The number of steps must be positive.");
        return InInferenceMode(() => SamplePaths(ArimaEstimation.ToDoubles(history), steps));
    }

    /// <summary>
    /// The NumSamples sample paths of the <paramref name="steps"/> values after <paramref name="history"/> (the
    /// official pipeline's <c>predict</c>), one row per sample.
    /// </summary>
    public Matrix<T> SampleForecasts(Vector<T> history, int steps)
        => new(SamplePaths(history, steps).Select(path => (IEnumerable<T>)ArimaEstimation.ToVector<T>(path).ToArray()));

    /// <summary>
    /// The given quantiles of the sample paths at each of the <paramref name="steps"/> steps after
    /// <paramref name="history"/> (torch.quantile's linear interpolation, as the official <c>predict_quantiles</c>).
    /// </summary>
    public Dictionary<double, Vector<T>> ForecastWithQuantiles(Vector<T> history, double[] quantiles, int steps)
    {
        if (quantiles is null || quantiles.Length == 0) throw new ArgumentException("Give at least one quantile.", nameof(quantiles));
        if (quantiles.Any(q => !(q >= 0 && q <= 1))) throw new ArgumentOutOfRangeException(nameof(quantiles), "Quantiles must be in [0, 1].");
        var paths = SamplePaths(history, steps);
        return quantiles.Distinct().ToDictionary(q => q, q => ArimaEstimation.ToVector<T>(
            Enumerable.Range(0, steps).Select(h => ChronosT5<T>.Quantile(paths.Select(path => path[h]), q)).ToArray()));
    }

    private double[][] Rows(Tensor<T> values, string name)
    {
        var data = values.ToArray();
        int[] shape = values.Shape.ToArray();
        int rows, length;
        if (shape.Length == 1) (rows, length) = (1, shape[0]);
        else if (shape.Length == 2) (rows, length) = (shape[0], shape[1]);
        else if (shape.Length == 3 && shape[2] == 1) (rows, length) = (shape[0], shape[1]);
        else throw new ArgumentException($"Chronos reads series [L], [B, L] or [B, L, 1]; got [{string.Join(", ", shape)}].", name);
        if (length == 0) throw new ArgumentException("A series has no values.", name);
        var result = new double[rows][];
        for (int r = 0; r < rows; r++)
        {
            result[r] = new double[length];
            for (int t = 0; t < length; t++) result[r][t] = NumOps.ToDouble(data[r * length + t]);
        }
        return result;
    }

    private Tensor<T> Shaped(Tensor<T> input, double[][] rows, int width)
    {
        bool single = input.Rank == 1;
        var output = new Tensor<T>(single ? new[] { width } : new[] { rows.Length, width });
        for (int r = 0; r < rows.Length; r++)
            for (int h = 0; h < width; h++) output[r * width + h] = NumOps.FromDouble(rows[r][h]);
        return output;
    }

    private double[][] Medians(double[][] contexts, int steps)
    {
        var result = new double[contexts.Length][];
        for (int r = 0; r < contexts.Length; r++)
        {
            var paths = SamplePaths(contexts[r], steps);
            result[r] = new double[steps];
            for (int h = 0; h < steps; h++) result[r][h] = ChronosT5<T>.Median(paths.Select(p => p[h]));
        }
        return result;
    }

    /// <summary>
    /// The PredictionLength-step forecast of a context <c>[L]</c> (or of each row of <c>[B, L]</c>): the median of the
    /// sampled paths, or, given <paramref name="quantiles"/>, those quantiles of them (torch.quantile's linear
    /// interpolation), quantile-major.
    /// </summary>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (historicalData is null) throw new ArgumentNullException(nameof(historicalData));
        var contexts = Rows(historicalData, nameof(historicalData));
        int steps = Core.Settings.PredictionLength;
        if (quantiles is null || quantiles.Length == 0) return Shaped(historicalData, Medians(contexts, steps), steps);
        if (quantiles.Any(q => !(q >= 0 && q <= 1))) throw new ArgumentOutOfRangeException(nameof(quantiles), "Quantiles must be in [0, 1].");
        var result = new double[contexts.Length][];
        for (int r = 0; r < contexts.Length; r++)
        {
            var paths = SamplePaths(contexts[r], steps);
            result[r] = new double[quantiles.Length * steps];
            for (int q = 0; q < quantiles.Length; q++)
                for (int h = 0; h < steps; h++)
                    result[r][q * steps + h] = ChronosT5<T>.Quantile(paths.Select(p => p[h]), quantiles[q]);
        }
        return Shaped(historicalData, result, quantiles.Length * steps);
    }

    /// <summary>The <paramref name="steps"/>-step median forecast, continuing past PredictionLength as the official
    /// pipeline does (the context extended by the median so far).</summary>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "The number of steps must be positive.");
        return Shaped(input, Medians(Rows(input, nameof(input)), steps), steps);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Forecast(input, quantiles: null);

    /// <summary>
    /// The encoder states of the context's tokens (the official pipeline's <c>embed</c>): <c>[L + 1, d_model]</c> for
    /// a context <c>[L]</c> (the last ContextLength values and EOS).
    /// </summary>
    public override Tensor<T> Embed(Tensor<T> series)
    {
        if (series is null) throw new ArgumentNullException(nameof(series));
        var rows = Rows(series, nameof(series));
        if (rows.Length != 1) throw new ArgumentException("Embed reads one series.", nameof(series));
        var (ids, mask, _) = Core.Tokenizer.Context(WithoutTrend(rows[0], Slope(rows[0]), -rows[0].Length + 1));
        var tokens = new Tensor<T>(new[] { ids.Length });
        for (int i = 0; i < ids.Length; i++) tokens[i] = NumOps.FromDouble(ids[i]);
        return Core.Network.Encode(tokens, IsTrainingMode, TrainingRandom, mask);
    }

    /// <summary>The differentiable function of the input this model defines: the encoder states (see
    /// <see cref="Embed"/>). Training does not use it; it takes the token cross-entropy of a context and its future.</summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => Embed(input);

    #endregion

    #region Training

    /// <summary>
    /// One step of the paper's recipe on contexts and the PredictionLength values after each (one series each, or a
    /// batch of rows): the cross-entropy of the future's tokens, averaged over the batch's tokens, with dropout on.
    /// </summary>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
    {
        var windows = Windows(input, target);
        var optimizer = _optimizer ?? throw new InvalidOperationException("The Chronos optimizer is not built.");
        var random = TrainingRandom;
        var parameters = AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Layers.OfType<LayerBase<T>>().ToList());
        LastLoss = AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(parameters,
            () => Core.BatchLoss(windows, training: true, random), ResolveCustomStepOptimizer(optimizer),
            onGradients: gradients => PublishParameterGradients(gradients));
        return true;
    }

    private List<(double[] Context, double[] Future)> Windows(Tensor<T> input, Tensor<T> target)
    {
        var contexts = Rows(input, nameof(input));
        var futures = Rows(target, nameof(target));
        if (contexts.Length != futures.Length)
            throw new ArgumentException($"{contexts.Length} contexts but {futures.Length} targets.", nameof(target));
        if (futures[0].Length != Core.Settings.PredictionLength)
            throw new ArgumentException(
                $"Chronos trains on the PredictionLength ({Core.Settings.PredictionLength}) values after each context; got {futures[0].Length}.",
                nameof(target));
        return contexts.Zip(futures, (c, f) => WithoutTrend(c, f)).ToList();
    }

    /// <summary>Chronos trains on a supervised objective: the token cross-entropy of a context's future.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <summary>The future values are the target as given.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The objective training descends, without dropout: the token cross-entropy of the target given the
    /// input, averaged over the batch's tokens. (Its forecasts are sampled values, outside that loss's domain.)</summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Core.BatchLoss(Windows(input, target), training: false, TrainingRandom)[0];
    }

    /// <summary>The activations of the layer calls a forecast makes (the network is not a chain of its layers).</summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    #endregion

    #region Metrics

    /// <inheritdoc/>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        // Summed in double and divided once: a Half sum of squared errors passes 65504 long before the mean does.
        var (mse, mae, _) = MeanSquaredAndAbsoluteError(predictions, actuals);
        return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) };
    }

    /// <summary>Chronos normalizes inside its tokenizer (mean scaling), so the input passes through unchanged.</summary>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input) => input;

    /// <inheritdoc/>
    /// <remarks>Callers pass the real-valued series: the tokenizer (mean scaling and uniform binning) turns it into
    /// token ids before the embedding, so the embedding's index domain describes the tokenizer's output, not the
    /// model's input. Reading it off Layers[0] made <c>Predict</c> reject the raw series that <c>Forecast</c> and
    /// <c>PredictCore</c> accept.</remarks>
    public override LayerInputDomain GetInputDomain(int[]? inputShape) => LayerInputDomain.Continuous;

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(Core.Settings.ContextLength),
            ["PredictionLength"] = NumOps.FromDouble(Core.Settings.PredictionLength),
            ["NumTokens"] = NumOps.FromDouble(Core.Settings.NumTokens),
            ["ModelDim"] = NumOps.FromDouble(Core.Settings.ModelDim),
            ["NumLayers"] = NumOps.FromDouble(Core.Settings.NumLayers),
            ["NumSamples"] = NumOps.FromDouble(Core.Settings.NumSamples),
            ["LastLoss"] = LastLoss is not null ? LastLoss : NumOps.Zero,
        };
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "Chronos-T5",
            Description = "Chronos-T5: a T5 language model over mean-scaled, uniformly binned time series tokens",
            Complexity = ParameterCount,
            FeatureCount = 1,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ContextLength", Core.Settings.ContextLength },
                { "PredictionLength", Core.Settings.PredictionLength },
                { "NumTokens", Core.Settings.NumTokens },
                { "ModelDim", Core.Settings.ModelDim },
                { "NumLayers", Core.Settings.NumLayers },
                { "ModelSize", ModelSize.ToString() },
            }
        };
    }

    #endregion
}
